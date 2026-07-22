import numpy as np
import pandas as pd
import json
from write_lmdb import write_lmdb
import random
from rdkit.Chem import GetPeriodicTable
random.seed(42)

# atomic_nums = [6, 8, 1, 7]  # C, O, H, N
# symbols = [ptable.GetElementSymbol(num) for num in atomic_nums]

def log_norm(data, log_base=None):
    for i in range(len(data)):
        XAS_Intensity = data.iloc[i]['XAS_Intensity']
        min_value = np.min(XAS_Intensity)
        max_value = np.max(XAS_Intensity)
        new_XAS = (XAS_Intensity - min_value) / (max_value - min_value)
        data.at[i, 'XAS_Intensity'] = new_XAS
    return data

def parse_stru(file_path):
    data = pd.read_pickle(file_path)
    data = log_norm(data)
    atoms_list = []
    labels = []
    for i in range(len(data)):
        local_structure = data.iloc[i]['local_structure']
        XAS_Intensity = data.iloc[i]['XAS_Intensity']
        atoms_list.append(local_structure)
        labels.append(XAS_Intensity)
    return atoms_list, labels


def generate_test_id(data_size, test_ratio=0.2):
    test_size = int(data_size * test_ratio)
    all_indices = list(range(data_size))
    test_indices = random.sample(all_indices, test_size)
    return test_indices

def parse_geo_file(lines):
    molecule_ids_list = []
    atoms_list = []
    coordinates_list = []
    i = 0
    for line in lines:
        molecule_id = int(i)
        atoms = line.numbers
        coordinates = line.positions

        ptable = GetPeriodicTable()
        atoms = [ptable.GetElementSymbol(int(num)) for num in atoms]

        molecule_ids_list.append(molecule_id)
        atoms_list.append(atoms)
        coordinates_list.append(np.array(coordinates))
        i += 1
    return molecule_ids_list, atoms_list, coordinates_list

def parse_spec_file(lines, labels):
    molecule_ids_list = []
    atoms_list = []
    spec_list = []

    i = 0
    for line in lines:
        molecule_id = int(i)
        atoms = line.numbers
        molecule_ids_list.append(molecule_id)
        atoms_list.append(atoms)
        spec_list.append(labels[i])
        i += 1

    return molecule_ids_list, atoms_list, spec_list

if __name__ == '__main__':
    file_path = r'/internfs/zsy/proj/NMRNet/data/local_with_spec_20250519.pkl'
    atoms_list, labels = parse_stru(file_path)

    molecule_ids_geo, atoms_geo, coordinates = parse_geo_file(atoms_list)

    molecule_ids_nmr, atoms_nmr, spec_data = parse_spec_file(atoms_list, labels)

    testid = generate_test_id(len(atoms_list))

    train_data = []
    test_data = []

    for i in range(len(molecule_ids_nmr)):
        ret = {
        'atoms': atoms_geo[i],
        'coordinates': np.array(coordinates[i]),
        'atoms_target': np.array(spec_data[i]),
        'atoms_target_mask': np.array([1]*len(atoms_geo[i])),
        }
        print("atoms_geo[i]:", atoms_geo[i])
        print("np.array(coordinates[i]):", np.array(coordinates[i]).shape)
        print("np.array(spec_data[i]:", np.array(spec_data[i]).shape)
        print("np.array([1]*len(atoms_geo[i]):", np.array([1]*len(atoms_geo[i])).shape)

        if i in testid:
            test_data.append(ret)
        else:
            train_data.append(ret)

    # mode = 'train'
    # write_lmdb(f'/internfs/zsy/proj/NMRNet/data/spec_old/{mode}.lmdb', train_data)
    # mode = 'valid'
    # write_lmdb(f'/internfs/zsy/proj/NMRNet/data/spec_old/{mode}.lmdb', test_data)

