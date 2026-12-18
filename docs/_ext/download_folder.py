import fnmatch
import os
import zipfile
from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.util.docutils import SphinxDirective
from sphinx.util import logging

logger = logging.getLogger(__name__)

# Build, workflow and media files that are not part of a runnable example.
EXCLUDED_NAMES = (
    "CMakeLists.txt",
    "CMakeFiles",
    "Snakefile",
    "benchmark_config.yaml",
    "OUTPUT_FILES",
    ".snakemake",
    ".gitignore",
    "__pycache__",
    "*.pyc",
    ".DS_Store",
    "*.rst",
    "*.mp4",
    "*.gif",
)


def _is_excluded(name, excluded):
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in excluded)


def _collect_entries(folder, excluded):
    """Return sorted (absolute path, archive name) pairs below ``folder``.

    Directories are listed too (archive name ends in ``/``), as
    ``shutil.make_archive`` does.
    """
    entries = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not _is_excluded(d, excluded)]
        for name in dirs + [f for f in files if not _is_excluded(f, excluded)]:
            abs_path = os.path.join(root, name)
            arcname = os.path.relpath(abs_path, folder).replace(os.sep, "/")
            if name in dirs:
                arcname += "/"
            entries.append((abs_path, arcname))
    return sorted(entries, key=lambda entry: entry[1])


class DownloadFolderDirective(SphinxDirective):
    """
    Directive to download an entire folder as a zip file.

    The path is relative to the current page, or to the documentation source
    root when it starts with ``/`` (as for ``literalinclude``). Build and
    workflow files (CMake files, ``Snakefile``, ``benchmark_config.yaml``,
    ``OUTPUT_FILES/``, ``.snakemake/``, caches) are left out of the zip;
    ``:include-workflow:`` adds the ``Snakefile`` back. ``:exclude:`` takes
    more file or directory name patterns (space separated) to leave out.

    Usage:
        .. download-folder:: path/to/folder
           :filename: custom_name.zip
           :text: Download my folder

        .. download-folder:: /../benchmarks/src/dim2/Tromp_2005
           :filename: tromp_2005.zip
           :include-workflow:

        .. download-folder:: .
           :exclude: legacy_meshes *.tar.bz2
    """

    has_content = False
    required_arguments = 1
    optional_arguments = 0
    final_argument_whitespace = True
    option_spec = {
        "filename": directives.unchanged,
        "text": directives.unchanged,
        "include-workflow": directives.flag,
        "exclude": directives.unchanged_required,
    }

    def run(self):
        env = self.env
        folder_path = self.arguments[0]

        _, abs_folder_path = env.relfn2path(folder_path)
        abs_folder_path = os.fspath(abs_folder_path)

        if not os.path.isdir(abs_folder_path):
            logger.warning(
                f"Folder not found: {abs_folder_path}", location=self.get_location()
            )
            return []

        # Determine the zip filename
        if "filename" in self.options:
            zip_filename = self.options["filename"]
            if not zip_filename.endswith(".zip"):
                zip_filename += ".zip"
        else:
            folder_name = os.path.basename(abs_folder_path.rstrip(os.sep))
            zip_filename = f"{folder_name}.zip"

        # Create zip in the same directory as the output HTML file
        # Get the output directory for the current document
        docname_path = env.docname.replace(os.sep, "/")
        output_doc_dir = os.path.join(env.app.outdir, os.path.dirname(docname_path))
        os.makedirs(output_doc_dir, exist_ok=True)

        zip_path = os.path.join(output_doc_dir, zip_filename)

        excluded = EXCLUDED_NAMES
        if "include-workflow" in self.options:
            excluded = tuple(name for name in excluded if name != "Snakefile")
        excluded += tuple(self.options.get("exclude", "").split())

        # Entries sit at the archive root, without the folder name as prefix.
        try:
            entries = _collect_entries(abs_folder_path, excluded)
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
                for abs_path, arcname in entries:
                    archive.write(abs_path, arcname)
                    if not arcname.endswith("/"):
                        env.note_dependency(abs_path)
            logger.info(f"Created zip: {zip_path}")
        except Exception as e:
            logger.warning(
                f"Failed to create zip for {folder_path}: {e}",
                location=self.get_location(),
            )
            return []

        # Determine link text
        link_text = self.options.get(
            "text", f"Download {os.path.basename(abs_folder_path)}"
        )

        # Simple relative path - just the filename since it's in the same directory
        download_path = zip_filename

        # Create a reference node for the download link (keep simple relative path)
        reference = nodes.reference("", "", internal=False, refuri=download_path)
        reference += nodes.Text(f"{link_text} here")

        # Wrap link in a paragraph with "Download " prefix
        link_paragraph = nodes.paragraph()
        link_paragraph += nodes.Text("Download ")
        link_paragraph += reference

        # Build full URL for curl/wget commands
        # Get ReadTheDocs environment variables
        version = os.environ.get("READTHEDOCS_VERSION")
        version_type = os.environ.get("READTHEDOCS_VERSION_TYPE")
        project_slug = os.environ.get("READTHEDOCS_PROJECT", "specfem2d-kokkos")

        # Determine base URL based on build type
        if version_type == "external":
            # PR build - use the special PR build URL format
            base_url = f"https://{project_slug}--{version}.org.readthedocs.build"
        else:
            # Regular build (branch, tag, or latest)
            base_url = getattr(env.config, "html_baseurl", "").rstrip("/")
            if not base_url:
                base_url = f"https://{project_slug}.readthedocs.io"

        # Fallback version if not on ReadTheDocs
        if not version:
            version = getattr(env.config, "version", "latest")

        # Construct full URL for curl/wget instructions
        doc_dir = os.path.dirname(docname_path)
        if doc_dir:
            full_url = f"{base_url}/en/{version}/{doc_dir}/{zip_filename}"
        else:
            full_url = f"{base_url}/en/{version}/{zip_filename}"

        # Add instructions paragraph
        instructions = nodes.paragraph()
        instructions += nodes.Text("Or download using command line:")

        # Create code block with curl and wget commands using full URL
        curl_command = f"curl -O {full_url}"
        wget_command = f"wget {full_url}"
        code_text = f"# Using curl:\n{curl_command}\n\n# Using wget:\n{wget_command}"

        code_block = nodes.literal_block(code_text, code_text)
        code_block["language"] = "bash"

        return [link_paragraph, instructions, code_block]


def setup(app):
    app.add_directive("download-folder", DownloadFolderDirective)

    return {
        "version": "0.1",
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
