import numpy as np
from tqdm.auto import tqdm, trange
import glob
import torch
import random


class TensorDict:
    def __init__(self, tensor: torch.tensor, keys: list):
        """
        Initialize the TensorDict class with a tensor and corresponding keys.
        tensor: A PyTorch tensor, ideally with the last dimension equal to the number of keys.
        keys: A list of keys corresponding to the tensor's last dimension.
        """
        self.num_index = 4
        if tensor.shape[self.num_index] != len(keys):
            raise ValueError(
                f"The number of keys must match the size of the tensor's {self.num_index} dimension."
            )
        self.tensor = tensor
        self.device = tensor.device
        self.keys = keys
        self.key_to_index = {key: i for i, key in enumerate(keys)}

    def __getitem__(self, key: list) -> torch.tensor:
        """
        Optimized: Retrieve a slice of the tensor corresponding to the given key using vectorized indexing.
        For keys like 'h', construct a symmetric tensor from elements 'h11', 'h12', etc.
        For keys like 'Gamma', construct a vector from elements 'Gamma1', 'Gamma2', 'Gamma3'.
        """
        # Symmetric 3x3 tensor case (e.g. h, A)
        if key == "h" or key == "A":
            # Prepare all ij pairs for upper triangle (i <= j)
            idx_pairs = [(i, j) for i in range(3) for j in range(i, 3)]
            key_names = [f"{key}{i+1}{j+1}" for i, j in idx_pairs]
            indices = [self.key_to_index[k] for k in key_names]
            # Gather all unique elements in one go
            vals = torch.index_select(self.tensor, self.num_index, torch.tensor(indices, device=self.device))
            # Now fill symmetric matrix
            shape = self.tensor.shape[:self.num_index] + (3, 3) + self.tensor.shape[(self.num_index + 1):]
            h_tensor = torch.zeros(shape, dtype=self.tensor.dtype, device=self.device)
            for idx, (i, j) in enumerate(idx_pairs):
                if len(self.tensor.shape[(self.num_index + 1):]) == 2:
                    # 2nd derivatives
                    h_tensor[..., i, j, :, :] = vals[..., idx, :, :]
                    h_tensor[..., j, i, :, :] = vals[..., idx, :, :]
                elif len(self.tensor.shape[(self.num_index + 1):]) == 1:
                    # 1st derivatives
                    h_tensor[..., i, j, :] = vals[..., idx, :]
                    h_tensor[..., j, i, :] = vals[..., idx, :]
                else:
                    # reference term
                    h_tensor[..., i, j] = vals[..., idx]
                    h_tensor[..., j, i] = vals[..., idx]
            return h_tensor
        # Vector case (e.g. Gamma, shift, B)
        elif (key == "Gamma") or (key == "shift") or (key == "B"):
            indices = [self.key_to_index[f"{key}{i+1}"] for i in range(3)]
            return torch.index_select(
                self.tensor, self.num_index, torch.tensor(indices, device=self.device)
            )
        # Scalar case
        elif key in self.key_to_index:
            return torch.index_select(
                self.tensor,
                self.num_index,
                torch.tensor([self.key_to_index[key]], device=self.device),
            ).squeeze(self.num_index)
        else:
            raise KeyError(f"Key '{key}' not found.")


def get_binary_data(filename: str, num_variables: int) -> list:
    """
    Reads binary data from a file and returns it as a list of numpy arrays.

    Each array in the list represents a chunk of data from the file. The function
    assumes that each element in the file is a 64-bit double (8 bytes).

    Parameters:
    filename (str): The path to the binary file to be read.
    num_variables (int): The number of variables (doubles) to read in each chunk.

    Returns:
    list: A list of numpy arrays, each containing 'num_variables' elements read
          from the file.
    """
    data_list = []
    length = 0

    with open(filename, "rb") as f:
        while True:
            # Try reading a chunk of data. If unsuccessful, break.
            chunk = f.read(num_variables * 8)  # 8 bytes per double
            if not chunk:
                break

            # Convert the chunk to a numpy array and append it to the list
            array = np.frombuffer(chunk, dtype=np.float64)
            data_list.append(array)
            length += 1
    return data_list


def get_many_binary_files(filenames: str, num_variables: int, sample_size: int = None) -> np.ndarray:
    """
    Reads multiple binary files specified by a pattern and returns their data as a numpy array.
    Each element in the array represents data read from one file. The function assumes that each
    element in the files is a 64-bit double.
    If sample_size is set, randomly select sample_size files to load (file-level sampling).
    """
    FilenamesList = glob.glob(filenames)
    if sample_size is not None and sample_size < len(FilenamesList):
        FilenamesList = random.sample(FilenamesList, sample_size)
    print(f"[DEBUG] Number of files to load: {len(FilenamesList)} (sample_size={sample_size})")
    tmp = []
    print("Loading data")
    for i in tqdm(FilenamesList):
        data = get_binary_data(i, num_variables)
        print(f"File: {i}, box count: {len(data)}")
        tmp += data
    return np.array(tmp)


def get_many_binary_files_as_array(filenames: str, num_variables: int) -> np.ndarray:
    """
    Reads multiple binary files specified by a pattern and returns their data as a list
    of numpy arrays.

    Each array in the list represents the data from one file. The function assumes that each
    element in the files is a 64-bit double.

    Parameters:
    filenames (str): A pattern string to match filenames. Can include wildcard characters.
    num_variables (int): The number of variables (doubles) to read in each chunk from each file.

    Returns:
    list: A list of numpy arrays, each containing the data read from individual files.
    """
    FilenamesList = glob.glob(filenames)
    tmp = []
    print("Loading data")
    for i in tqdm(FilenamesList):
        tmp.append(get_binary_data(i, num_variables))
    return tmp


def get_box_format(filenames, num_variables, boxsize=16, sample_size=None):
    """
    Reads multiple binary files and reshapes the combined data into a specified 'box' format.

    The function reads data from files matching the given pattern, combines them into a tensor,
    and then reshapes this tensor to have a specified 'box' size along spatial dimensions.
    If sample_size is not None, only sample_size boxes will be loaded.

    Parameters:
    filenames (str): A pattern string to match filenames. Can include wildcard characters.
    num_variables (int): The number of variables (doubles) to read from each file.
    boxsize (int): The size of the box to reshape each spatial dimension.
    sample_size (int, optional): Number of boxes to sample. If None, use all.

    Returns:
    torch.Tensor: A PyTorch tensor containing the reshaped data.
    """
    tmp = get_many_binary_files(filenames, num_variables, sample_size=sample_size)
    tmp = torch.tensor(tmp)
    sizevector = tmp.shape[-1]
    numberfiles = tmp.shape[0]
    # Reshape the tensor to the specified box size
    tmp = tmp.reshape(-1, boxsize, boxsize, boxsize, sizevector)
    # Making sure (0,1,2) = x,y,z corresponds to coords in GRChombo (reshape produces (0,1,2) = z,y,x)
    tmp = tmp.permute(0, 3, 2, 1, 4)
    # tmp: (num_boxes, num_variables, boxsize(x), boxsize(y), boxsize(z))
    tmp = tmp.permute(0, 4, 1, 2, 3)
    return tmp


def cut_ghosts(tensor: torch.Tensor) -> torch.Tensor:
    """
    Trims 'ghost' cells from the spatial dimensions of a tensor.

    This function removes 2 cells from both ends of each of the second,
    third, and fourth dimensions (1, 2, 3 in zero-indexing), reducing
    each of these dimensions by a total of 4 cells.

    Parameters:
    tensor (torch.Tensor): The tensor to be trimmed.

    Returns:
    torch.Tensor: The trimmed tensor.
    """
    for dim in range(1, 4):
        tensor = tensor.narrow(dim, 2, tensor.size(dim) - 4)
    return tensor


# A list with all the keys (including derivative keys )
keys_all = [
    "chi",
    "h11",
    "h12",
    "h13",
    "h22",
    "h23",
    "h33",
    "K",
    "A11",
    "A12",
    "A13",
    "A22",
    "A23",
    "A33",
    "Theta",
    "Gamma1",
    "Gamma2",
    "Gamma3",
    "lapse",
    "shift1",
    "shift2",
    "shift3",
    "B1",
    "B2",
    "B3",
    "dx_chi",
    "dx_h11",
    "dx_h12",
    "dx_h13",
    "dx_h22",
    "dx_h23",
    "dx_h33",
    "dx_K",
    "dx_A11",
    "dx_A12",
    "dx_A13",
    "dx_A22",
    "dx_A23",
    "dx_A33",
    "dx_Theta",
    "dx_Gamma1",
    "dx_Gamma2",
    "dx_Gamma3",
    "dx_lapse",
    "dx_shift1",
    "dx_shift2",
    "dx_shift3",
    "dx_B1",
    "dx_B2",
    "dx_B3",
    "dy_chi",
    "dy_h11",
    "dy_h12",
    "dy_h13",
    "dy_h22",
    "dy_h23",
    "dy_h33",
    "dy_K",
    "dy_A11",
    "dy_A12",
    "dy_A13",
    "dy_A22",
    "dy_A23",
    "dy_A33",
    "dy_Theta",
    "dy_Gamma1",
    "dy_Gamma2",
    "dy_Gamma3",
    "dy_lapse",
    "dy_shift1",
    "dy_shift2",
    "dy_shift3",
    "dy_B1",
    "dy_B2",
    "dy_B3",
    "dz_chi",
    "dz_h11",
    "dz_h12",
    "dz_h13",
    "dz_h22",
    "dz_h23",
    "dz_h33",
    "dz_K",
    "dz_A11",
    "dz_A12",
    "dz_A13",
    "dz_A22",
    "dz_A23",
    "dz_A33",
    "dz_Theta",
    "dz_Gamma1",
    "dz_Gamma2",
    "dz_Gamma3",
    "dz_lapse",
    "dz_shift1",
    "dz_shift2",
    "dz_shift3",
    "dz_B1",
    "dz_B2",
    "dz_B3",
    "Ham",
    "Mom1",
    "Mom2",
    "Mom3",
]

keys = [
    "chi",
    "h11",
    "h12",  # 张量
    "h13",
    "h22",
    "h23",
    "h33",
    "K",  # 标量
    "A11",
    "A12",
    "A13",
    "A22",
    "A23",
    "A33",
    "Theta",
    "Gamma1",
    "Gamma2",
    "Gamma3",
    "lapse",  # 三维标量
    "shift1",
    "shift2",  # 向量
    "shift3",
    "B1",
    "B2",
    "B3",
]

# Boson-star variable registry:
# keep the original 25 GR/CCZ4 variables and append the four complex scalar fields.
keys_boson = keys + [
    "phi_Re",
    "phi_Im",
    "Pi_Re",
    "Pi_Im",
]