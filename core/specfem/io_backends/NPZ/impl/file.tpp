#pragma once

#include "file.hpp"

#ifndef NO_NPZ
template <typename value_type>
void specfem::io_backends::impl::NPZ::File<specfem::io::write>::write(
    const value_type *data, const std::vector<size_t> &dims,
    const std::string &path, const bool fortran_order) {
  if (!stream.is_open()) {
    std::ostringstream oss;
    oss << "ERROR : File is closed for writing " << path;
    throw std::runtime_error(oss.str());
  }

  const size_t nels = specfem::io_backends::impl::value_count(dims);

  stream.seekp(global_header_offset, std::ios::beg);

  // Strings are stored as NumPy byte-string records; copying the std::string
  // object representation would store process-local pointers.
  NPYString npy_header;
  std::vector<char> string_records;
  const char *payload = nullptr;
  size_t payload_size = 0;
  if constexpr (std::is_same_v<value_type, std::string>) {
    const size_t width =
        specfem::io_backends::impl::NPY::string_record_width(data, nels);
    string_records =
        specfem::io_backends::impl::NPY::pack_string_records(data, nels, width);
    npy_header = specfem::io_backends::impl::NPY::create_npy_header(
        dims, specfem::io_backends::impl::NPY::map_type<std::string>(), width,
        fortran_order);
    payload = string_records.data();
    payload_size = string_records.size();
  } else {
    npy_header =
        specfem::io_backends::impl::NPY::create_npy_header<value_type>(
            dims, fortran_order);
    payload = reinterpret_cast<const char *>(data);
    payload_size = nels * sizeof(value_type);
  }
  size_t nbytes = payload_size + npy_header.size();

  // The zip headers store sizes and offsets in 32 bits (no zip64 support).
  constexpr size_t local_header_fixed_size = 30;
  const size_t archive_end =
      global_header_offset + local_header_fixed_size + path.size() + nbytes;
  if (archive_end > std::numeric_limits<uint32_t>::max()) {
    std::ostringstream oss;
    oss << "ERROR : Writing dataset " << path << " (" << nbytes
        << " bytes) would grow " << file_path
        << " beyond the 4 GiB limit of the NPZ backend. Use the HDF5 or "
           "ADIOS2 backend for larger outputs.";
    throw std::runtime_error(oss.str());
  }

  // get the CRC of the data to be added
  uint32_t crc = crc32(0L, (uint8_t *)&npy_header[0], npy_header.size());
  crc = crc32(crc, (const uint8_t *)payload, payload_size);

  // build the local header
  NPYString local_header;
  local_header += "PK";                  // first part of sig
  local_header += (uint16_t)0x0403;      // second part of sig
  local_header += (uint16_t)20;          // min version to extract
  local_header += (uint16_t)0;           // general purpose bit flag
  local_header += (uint16_t)0;           // compression method
  local_header += (uint16_t)0;           // file last mod time
  local_header += (uint16_t)0;           // file last mod date
  local_header += (uint32_t)crc;         // crc
  local_header += (uint32_t)nbytes;      // compressed size
  local_header += (uint32_t)nbytes;      // uncompressed size
  local_header += (uint16_t)path.size(); // path length
  local_header += (uint16_t)0;           // extra field length
  local_header += path;

  // build global header
  global_header += "PK";             // first part of sig
  global_header += (uint16_t)0x0201; // second part of sig
  global_header += (uint16_t)20;     // version made by
  global_header.insert(global_header.end(), local_header.begin() + 4,
                       local_header.begin() + 30);
  global_header += (uint16_t)0; // file comment length
  global_header += (uint16_t)0; // disk number where file starts
  global_header += (uint16_t)0; // internal file attributes
  global_header += (uint32_t)0; // external file attributes
  global_header +=
      (uint32_t)global_header_offset; // relative offset of local file header,
                                      // since it begins where the global
                                      // header used to begin
  global_header += path;

  // update meta data
  nrecs += 1;
  global_header_offset += nbytes + local_header.size();

  // build footer
  NPYString footer;
  footer += "PK";                           // first part of sig
  footer += (uint16_t)0x0605;               // second part of sig
  footer += (uint16_t)0;                    // number of this disk
  footer += (uint16_t)0;                    // disk where footer starts
  footer += (uint16_t)nrecs;                // number of records on this disk
  footer += (uint16_t)nrecs;                // total number of records
  footer += (uint32_t)global_header.size(); // nbytes of global headers
  footer += (uint32_t)global_header_offset; // offset of start of global
                                            // headers, since global header now
                                            // starts after newly written array
  footer += (uint16_t)0; // zip file comment length

  // write everything
  stream.write(&local_header[0], local_header.size());
  stream.write(&npy_header[0], npy_header.size());
  stream.write(payload, payload_size);
  stream.write(&global_header[0], global_header.size());
  stream.write(&footer[0], footer.size());
  if (!stream) {
    std::ostringstream oss;
    oss << "ERROR : Could not write dataset " << path << " to " << file_path;
    throw std::runtime_error(oss.str());
  }
}

template <typename value_type>
void specfem::io_backends::impl::NPZ::File<specfem::io::read>::read(
    value_type *data, const std::vector<size_t> &dims, const std::string &path,
    const bool fortran_order) {
  if (!stream.is_open()) {
    std::ostringstream oss;
    oss << "ERROR : File is closed for writing " << path;
    throw std::runtime_error(oss.str());
  }

  const size_t total_values =
      specfem::io_backends::impl::value_count(dims);
  int rank = dims.size();

  // whether cursor has reached the bottom of the file
  bool reached_bottom = false;

  while (1) {
    NPYString local_header(30);
    stream.read(&local_header[0], 30);
    std::streamsize header_res = stream.gcount();
    if (header_res != 30)
      throw std::runtime_error("npz_load: failed fread");

    // if we've reached the global header, stop reading
    if (local_header[2] != 0x03 || local_header[3] != 0x04) {
      if (!reached_bottom) {
        reached_bottom = true;
        stream.seekg(0, std::ios::beg);
        continue;
      } else {
        throw std::runtime_error("npz_load: variable " + path +
                                 " not found in file");
      }
    }

    // read in the variable name
    uint16_t name_len = *(uint16_t *)&local_header[26];
    std::string vname(name_len, ' ');
    // size_t vname_res = fread(&vname[0], sizeof(char), name_len, fp);
    stream.read(&vname[0], name_len);
    std::streamsize vname_res = stream.gcount();
    if (vname_res != name_len)
      throw std::runtime_error("npz_load: failed fread");

    // read in the extra field
    uint16_t extra_field_len = *(uint16_t *)&local_header[28];
    stream.seekg(extra_field_len, std::ios::cur); // skip past the extra field

    uint16_t compr_method = *reinterpret_cast<uint16_t *>(&local_header[0] + 8);

    if (compr_method != 0) {
      throw std::runtime_error(
          "npz_load: only uncompressed arrays are supported");
    }

    if (vname == path) {
      if constexpr (std::is_same_v<value_type, std::string>) {
        const auto header = specfem::io_backends::impl::NPY::read_npy_header(
            stream, specfem::io_backends::impl::NPY::map_type<std::string>());
        if (header.shape != dims) {
          std::ostringstream oss;
          oss << "ERROR : Dimension mismatch between dataset and file";
          throw std::runtime_error(oss.str());
        }
        specfem::io_backends::impl::NPY::check_fortran_order(
            header, fortran_order, file_path + "/" + path);
        std::vector<char> records(total_values * header.item_size);
        stream.read(records.data(), records.size());
        specfem::io_backends::impl::NPY::unpack_string_records(
            records, total_values, header.item_size, data);
        break;
      }

      const auto header =
          specfem::io_backends::impl::NPY::parse_npy_header<value_type>(stream);
      const std::vector<size_t> &shape = header.shape;
      if (rank != shape.size()) {
        std::ostringstream oss;
        oss << "ERROR : Rank mismatch between dataset and file";
        throw std::runtime_error(oss.str());
      }

      for (int i = 0; i < rank; ++i) {
        if (dims[i] != shape[i]) {
          std::ostringstream oss;
          oss << "ERROR : Dimension mismatch between dataset and file";
          throw std::runtime_error(oss.str());
        }
      }
      specfem::io_backends::impl::NPY::check_fortran_order(
          header, fortran_order, file_path + "/" + path);

      const size_t total_bytes = total_values * sizeof(value_type);
      stream.read(reinterpret_cast<char *>(data), total_bytes);
      if (stream.gcount() != static_cast<std::streamsize>(total_bytes)) {
        std::ostringstream oss;
        oss << "ERROR : Unexpected end of dataset " << path << " in "
            << file_path;
        throw std::runtime_error(oss.str());
      }
      break;
    } else {
      // skip past the data
      uint32_t size = *(uint32_t *)&local_header[22];
      stream.seekg(size, std::ios::cur);
    }
  }
}
#endif
