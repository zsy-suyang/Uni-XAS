import numpy as np
import pandas as pd
import json
import random
import os
from rdkit.Chem import GetPeriodicTable
from write_lmdb import write_lmdb
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import traceback

random.seed(42)  # 固定随机种子，确保可复现性

def parse_stru(file_path):
    """从pickle文件中加载数据, 提取结构、标签、吸收原子类型"""
    data = pd.read_pickle(file_path)
    print("Date: ",data.shape)
    data = data[data['absorbing_atom_type'] != 'H']
    print("Date: ",data.shape)
    structure_cols = [f'local_structure_by_dis_{i}' for i in range(3, 8)] + ['local_structure_by_cn']
    atoms_dict = {col: data[col].values.tolist() for col in structure_cols}
    labels = [ele[:129] for ele in data['K-edge-spectrum-train'].values.tolist()]
    print("labels.shape: ", len(labels[0]))
    absorbing_atoms = data['absorbing_atom_type'].values.tolist()
    return atoms_dict, labels, absorbing_atoms, data.shape[0]

def normalize_x_by_element(labels, absorbing_atoms, output_csv_path: str, column_index: int = 0):
    labels = np.array(labels, dtype=float)  # shape: (N, 129)
    absorbing_atoms = np.array(absorbing_atoms)

    unique_elements = np.unique(absorbing_atoms)
    normed_labels = labels.copy()

    log_records = []

    for ele in unique_elements:
        ele_indices = np.where(absorbing_atoms == ele)[0]
        if len(ele_indices) == 0:
            continue

        target_column = labels[ele_indices, column_index]
        min_val = np.min(target_column)
        max_val = np.max(target_column)
        denom = max_val - min_val

        if denom > 1e-8:
            normalized_values = (target_column - min_val) / denom
        else:
            normalized_values = np.full_like(target_column, 0.5)

        normed_labels[ele_indices, column_index] = normalized_values

        log_records.append({
            "Element": ele,
            "Min_X": min_val,
            "Max_X": max_val
        })

    log_df = pd.DataFrame(log_records)
    log_df.to_csv(output_csv_path, index=False)

    return normed_labels

def generate_test_id(data_size, test_ratio=0.2):
    """从给定的数据大小中随机抽样生成测试集ID"""
    test_size = int(data_size * test_ratio)
    all_indices = list(range(data_size))
    return random.sample(all_indices, test_size)

def process_single_structure(structure):
    """处理单个结构数据，提取原子类型和坐标信息"""
    atoms = structure.numbers
    coords = structure.positions

    ptable = GetPeriodicTable()
    atoms_symbols = [ptable.GetElementSymbol(int(num)) for num in atoms]

    return atoms_symbols, np.array(coords)

# MODIFICATION 1: Add `absorbing_atoms` to the function signature
def process_batch_data(indices, feature_data, labels, absorbing_atoms, is_train=True):
    """批量处理数据"""
    data = []
    for idx in indices:
        atoms_symbols, coordinates = process_single_structure(feature_data[idx])
        if len(atoms_symbols) == 0:
            continue

        # MODIFICATION 2: Add the `absorbing_atom_type` to the output dictionary
        data.append({
            'atoms': atoms_symbols,
            'coordinates': coordinates,
            'atoms_target': np.array(labels[idx]),
            'atoms_target_mask': np.array([1] * len(atoms_symbols)),
            'absorbing_atom_type': absorbing_atoms[idx] # <-- ADDED THIS LINE
        })
    return data, is_train

# MODIFICATION 3: Add `absorbing_atoms` to the function signature to pass it down
def split_data_for_feature(feature_name, feature_data, labels, absorbing_atoms, total_size, output_dir):
    test_indices = generate_test_id(total_size)
    train_indices = [i for i in range(total_size) if i not in test_indices]

    with ThreadPoolExecutor(max_workers=16) as executor:  # max_workers
        futures = []
        # MODIFICATION 4: Pass `absorbing_atoms` to the call
        futures.append(executor.submit(process_batch_data, train_indices, feature_data, labels, absorbing_atoms, True))
        futures.append(executor.submit(process_batch_data, test_indices, feature_data, labels, absorbing_atoms, False))

        train_data, test_data = [], []
        for future in tqdm(as_completed(futures), total=2, desc=f"处理{feature_name}"):
            try:
                batch_data, is_train = future.result()
                if is_train:
                    train_data = batch_data
                else:
                    test_data = batch_data
            except Exception as e:
                print(f"处理{feature_name}时出错: {str(e)}")
                traceback.print_exc()

    feature_dir = f'{output_dir}/{feature_name}'
    os.makedirs(feature_dir, exist_ok=True)
    write_lmdb(f'{feature_dir}/train.lmdb', train_data)
    write_lmdb(f'{feature_dir}/valid.lmdb', test_data)

    return {
        "feature_name": feature_name,
        "total_samples": total_size,
        "train_samples": len(train_data),
        "test_samples": len(test_data),
        "test_indices": test_indices
    }

def split_data_by_element_for_feature(feature_name, feature_data, labels, absorbing_atoms, total_size, base_dir):
    """按吸收原子类型对单个特征数据进行划分"""
    meta_info = {
        "feature_name": feature_name,
        "total_samples": total_size,
        "test_ratio": 0.2,
        "elements": {}
    }

    unique_elements = list(set(absorbing_atoms))

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = []
        for element in unique_elements:
            element_indices = [i for i, atom in enumerate(absorbing_atoms) if atom == element]
            if len(element_indices) == 0:
                continue

            # MODIFICATION 5: Pass `absorbing_atoms` to `process_element_data`
            futures.append(executor.submit(
                process_element_data,
                element, element_indices, feature_name, feature_data,
                labels, absorbing_atoms, base_dir, meta_info
            ))

        for future in tqdm(as_completed(futures), total=len(futures), desc=f"处理{feature_name}元素划分"):
            try:
                element, element_meta = future.result()
                meta_info["elements"][element] = element_meta
            except Exception as e:
                print(f"处理元素{element}时出错: {str(e)}")
                traceback.print_exc()

    return meta_info

# MODIFICATION 6: Add `absorbing_atoms` to the function signature
def process_element_data(element, element_indices, feature_name, feature_data, labels, absorbing_atoms, base_dir, meta_info):
    """处理单个元素的数据"""
    element_test_ids = generate_test_id(len(element_indices))
    element_test_indices = [element_indices[i] for i in element_test_ids]
    element_train_indices = [idx for idx in element_indices if idx not in element_test_indices]

    # MODIFICATION 7: Pass `absorbing_atoms` to `process_batch_data`
    train_data, _ = process_batch_data(element_train_indices, feature_data, labels, absorbing_atoms, True)
    test_data, _ = process_batch_data(element_test_indices, feature_data, labels, absorbing_atoms, False)

    element_dir = f'{base_dir}/{feature_name}/{element}'
    os.makedirs(element_dir, exist_ok=True)
    write_lmdb(f'{element_dir}/train.lmdb', train_data)
    write_lmdb(f'{element_dir}/valid.lmdb', test_data)

    return element, {
        "total_samples": len(element_indices),
        "train_samples": len(train_data),
        "test_samples": len(test_data),
        "test_indices": element_test_indices
    }


def inverse_normalize_x(normed_labels, absorbing_atoms, csv_path, column_index: int = 0):
    """
    将归一化后的 x 起点还原为原始值。
    """
    normed_labels = np.array(normed_labels, dtype=float)
    absorbing_atoms = np.array(absorbing_atoms)

    log_df = pd.read_csv(csv_path)
    restored_labels = normed_labels.copy()

    for _, row in log_df.iterrows():
        ele = row["Element"]
        min_val = row["Min_X"]
        max_val = row["Max_X"]
        denom = max_val - min_val if (max_val - min_val) > 1e-8 else 1.0

        ele_indices = np.where(absorbing_atoms == ele)[0]
        norm_vals = normed_labels[ele_indices, column_index]
        restored_vals = norm_vals * denom + min_val
        restored_labels[ele_indices, column_index] = restored_vals

    return restored_labels


if __name__ == '__main__':
    file_path = r'/internfs/zsy/proj/NMRNet/data/tot_K_edge_spectral_no_nan_local_clean_err_100.pkl'
    print("正在加载数据...")
    atoms_dict, labels, absorbing_atoms, total_size = parse_stru(file_path)

    output_file = '/internfs/zsy/proj/NMRNet/output_spec_128/Energy_Ele_Norm.csv'
    labels = normalize_x_by_element(labels, absorbing_atoms, output_file, column_index=0)

    base_output_dir = '/internfs/zsy/proj/NMRNet/data/spec_128'
    all_meta_info = {}

    with tqdm(atoms_dict.items(), desc="处理特征") as feature_pbar:
        for feature_name, feature_data in feature_pbar:
            feature_pbar.set_postfix_str(f" 当前处理: {feature_name}")
            print(f"\n正在处理特征: {feature_name}")

            print("正在进行总体数据划分...")
            # MODIFICATION 8: Pass `absorbing_atoms` in the main call
            overall_meta = split_data_for_feature(feature_name, feature_data, labels, absorbing_atoms, total_size, base_output_dir)

            print("正在进行按元素数据划分...")
            element_meta = split_data_by_element_for_feature(
                feature_name, feature_data, labels,
                absorbing_atoms, total_size, base_output_dir
            )

            all_meta_info[feature_name] = {
                "overall": overall_meta,
                "by_element": element_meta
            }

    with open(f'{base_output_dir}/dataset_meta.json', 'w') as f:
        json.dump(all_meta_info, f, indent=4)

    print("\n数据处理完成! 已生成:")
    print(f"- 各特征数据集: {base_output_dir}/[feature_name]/")
    print(f"- 各特征按元素划分数据集: {base_output_dir}/[feature_name]/[element]/")
    print(f"- 元信息文件: {base_output_dir}/dataset_meta.json")