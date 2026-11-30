if [[ -z "${SPECFEM_DIR}" ]]; then
  echo "SPECFEM_DIR environment variable not set."
  echo "This script requires you to set SPECFEM_DIR to the repository root."
  exit
fi

mkdir -p OUTPUT_FILES

mkdir -p OUTPUT_FILES/MESH
python "${SPECFEM_DIR}/scripts/gmshlayerbuilder" 3d --top acoustic_free_surface --bottom absorbing --left absorbing --right absorbing --front absorbing --back absorbing --depth_block_km -7 interfaces.txt OUTPUT_FILES/MESH

mkdir -p OUTPUT_FILES/XDECOMPOSE
"${SPECFEM_DIR}/build/bin/xdecompose_mesh" -p xdecompose_par_file


mkdir -p OUTPUT_FILES/SPECFEM/SEISMO_NC
"${SPECFEM_DIR}/build/bin/specfem" 3d -p specfem_config.yaml
