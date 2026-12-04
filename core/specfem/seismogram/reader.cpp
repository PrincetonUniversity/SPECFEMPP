#include "specfem/seismogram/reader.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>

void specfem::seismogram::Reader::read() {

  if (type_ != specfem::enums::seismogram_format::ascii) {
    throw std::runtime_error("Only ASCII format is supported");
  }

  std::ifstream file(filename_);

  if (!file.is_open()) {
    throw std::runtime_error("File " + filename_ + " not found");
  }

  // Get the total number of lines in the file
  int nlines = 0;
  std::string line;

  while (std::getline(file, line)) {
    nlines++;
  }

  file.clear();
  file.seekg(0, std::ios::beg);

  if (nlines != samples_.extent(0)) {
    file.close();
    throw std::runtime_error("Error in reading seismogram file : " + filename_ +
                             " traces dont match with nsteps");
  }

  int nsteps = 0;

  while (std::getline(file, line)) {
    std::istringstream iss(line);
    double time, value;
    if (!(iss >> time >> value)) {
      throw std::runtime_error("Seismogram file " + filename_ +
                               " is not formatted correctly");
    }

    samples_(nsteps, 0) = time;
    samples_(nsteps, 1) = value;
    nsteps++;
  }

  file.close();

  return;
}
