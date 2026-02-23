import os


def create_directory_tree(full_filename):
    """
    Create a directory tree for a given file path.

    This function takes a full file path, splits it into directory components, and creates
    each directory in the hierarchy if it doesn't already exist.

    Parameters
    ----------
    full_filename : str
        The full path to the file, including the filename and extension.
        The path separator should be a backslash ('\\').

    Examples
    --------
        >>> create_directory_tree('E:\\datasets\\mesa\\processed_data\\h5\\model_output\\mesa-sleep-0012.h5')
        # This will create the following directories if they don't exist:
        # E:\
        # datasets\
        # processed_data\
        # h5\
        # model_output\

    Notes
    -----
        - The function assumes the use of Windows-style paths with backslashes.
        - It iteratively builds the directory path and creates each level.
        - If a directory in the path already exists, it is simply skipped.
    """
    full_filename_split = full_filename.split('\\')
    full_filename_reconstruction = ''
    for n in range(len(full_filename_split)):
        full_filename_reconstruction += full_filename_split[n] + '\\'
        if not os.path.isdir(full_filename_reconstruction):
            os.mkdir(full_filename_reconstruction)