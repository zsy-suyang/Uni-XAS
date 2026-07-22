import logging
import os
import sys
import pickle
import torch
from unicore import checkpoint_utils, distributed_utils, options, utils
from unicore.logging import progress_bar
from unicore import tasks
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=os.environ.get("LOGLEVEL", "INFO").upper(),
    stream=sys.stdout,
)
logger = logging.getLogger("unimat.inference")


def restore_energy_from_norm(norm_val, element, ele_energy_dict):
    if torch.is_tensor(norm_val):
        norm_val = norm_val.item()
    if element not in ele_energy_dict:
        raise ValueError(f"Element '{element}' not found in energy range dictionary.")
    min_x, max_x = ele_energy_dict[element]
    return norm_val * (max_x - min_x) + min_x

def plot_spectra_from_output(log_output, ele_energy_dict, cnt, element_list, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    predict_tensor = log_output['predict'].detach().cpu()
    target_tensor = log_output['target'].detach().cpu()
    batch_size = predict_tensor.shape[0]

    for i in range(batch_size):
        global_idx = cnt * batch_size + i
        if global_idx % 300 != 0:
            continue

        element = element_list[i] if i < len(element_list) else "Unknown"

        start_energy_pred = restore_energy_from_norm(predict_tensor[i, 0], element, ele_energy_dict)
        start_energy_target = restore_energy_from_norm(target_tensor[i, 0], element, ele_energy_dict)

        y_pred = predict_tensor[i, 1:].numpy()
        y_target = target_tensor[i, 1:].numpy()

        x_pred = np.linspace(start_energy_pred, start_energy_pred + (128 - 1), 128)
        shift = start_energy_target - start_energy_pred
        x_target = x_pred + shift

        plt.figure(figsize=(12, 7))
        plt.plot(x_pred, y_pred, label=f'Predicted ({element})', color='royalblue', linewidth=2.0)
        plt.plot(x_target, y_target, '--', label='Target (shifted to true start)', color='darkorange', linewidth=2.0)

        plt.axvline(x=start_energy_pred, color='blue', linestyle=':', alpha=0.6, label='Predicted Start Energy')
        plt.axvline(x=start_energy_target, color='red', linestyle=':', alpha=0.6, label='True Start Energy')

        offset = start_energy_target - start_energy_pred
        plt.text(
            start_energy_pred + 2, max(y_pred) * 0.95,
            f"ΔE = {offset:.3f} eV",
            fontsize=11,
            color='black',
            bbox=dict(facecolor='white', alpha=0.7, edgecolor='gray')
        )

        plt.title(f"Spectrum Comparison for {element}", fontsize=16)
        plt.xlabel("Energy (eV)", fontsize=12)
        plt.ylabel("Intensity", fontsize=12)
        plt.legend(fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.6)

        filename = f"spectrum_comparison_{element}_{global_idx+1}.png"
        filepath = os.path.join(save_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"[绘制完成] {filepath}")


def main(args):
    assert args.batch_size is not None, "Must specify batch size with --batch-size"

    use_fp16 = args.fp16
    use_cuda = torch.cuda.is_available() and not args.cpu
    if use_cuda:
        torch.cuda.set_device(args.device_id)

    logger.info(f"Loading model from {args.path}")
    state = checkpoint_utils.load_checkpoint_to_cpu(args.path)
    task = tasks.setup_task(args)
    model = task.build_model(args)
    model.load_state_dict(state["model"], strict=False)
    if use_fp16:
        model.half()
    if use_cuda:
        model.cuda()

    ele_range_df = pd.read_csv("/internfs/zsy/proj/NMRNet/output_spec_128/Energy_Ele_Norm.csv")
    ele_energy_dict = {row['Element']: (row['Min_X'], row['Max_X']) for _, row in ele_range_df.iterrows()}

    loss = task.build_loss(args)
    loss.eval()

    for subset in args.valid_subset.split(","):
        task.load_dataset(subset, combine=False, epoch=1)
        dataset = task.dataset(subset)

        if not os.path.exists(args.results_path):
            os.makedirs(args.results_path)

        fname = (args.path).split("/")[-2]
        save_path = os.path.join(args.results_path, f"{fname}_{subset}.out.pkl")

        itr = task.get_batch_iterator(
            dataset=dataset,
            batch_size=args.batch_size,
            ignore_invalid_inputs=True,
            required_batch_size_multiple=args.required_batch_size_multiple,
            seed=args.seed,
            num_shards=distributed_utils.get_data_parallel_world_size() if args.distributed_world_size > 1 else 1,
            shard_id=distributed_utils.get_data_parallel_rank() if args.distributed_world_size > 1 else 0,
            num_workers=args.num_workers,
            data_buffer_size=args.data_buffer_size,
        ).next_epoch_itr(shuffle=False)

        progress = progress_bar.progress_bar(itr, log_interval=args.log_interval)
        log_outputs = []
        all_preds = []
        all_targets = []

        for cnt, sample in enumerate(progress):
            if len(sample) == 0:
                continue

            sample = utils.move_to_cuda(sample) if use_cuda else sample

            if 'net_input' in sample and 'absorbing_atom_type' in sample['net_input']:
                element_list = sample['net_input']['absorbing_atom_type']
            else:
                element_list = ["Unknown"] * args.batch_size

            _, _, log_output = task.valid_step(sample, model, loss, test=True)
            progress.log({}, step=cnt)
            log_outputs.append(log_output)
            all_preds.append(log_output['predict'].detach().cpu())
            all_targets.append(log_output['target'].detach().cpu())

            # plot_spectra_from_output(
            #     log_output,
            #     ele_energy_dict,
            #     cnt=cnt,
            #     element_list=element_list,
            #     save_dir="/internfs/zsy/proj/NMRNet/plots/Comparison_128"
            # )

        logger.info(f"======== 评估指标 for subset: {subset} ========")
        
        all_preds_tensor = torch.cat(all_preds, dim=0)
        all_targets_tensor = torch.cat(all_targets, dim=0)

        y_true = all_targets_tensor.numpy()
        y_pred = all_preds_tensor.numpy()

        # overall_r2 = r2_score(y_true, y_pred)
        # overall_mae = mean_absolute_error(y_true, y_pred)
        # overall_mse = mean_squared_error(y_true, y_pred)
        # logger.info(f"[Overall]   R²: {overall_r2:.4f}, MAE: {overall_mae:.4f}, MSE: {overall_mse:.4f}")

        energy_true = y_true[:, 0]
        energy_pred = y_pred[:, 0]
        energy_r2 = r2_score(energy_true, energy_pred)
        energy_mae = mean_absolute_error(energy_true, energy_pred)
        energy_mse = mean_squared_error(energy_true, energy_pred)
        logger.info(f"[Energy]    R²: {energy_r2:.4f}, MAE: {energy_mae:.4f}, MSE: {energy_mse:.4f}")

        spectrum_true = y_true[:, 1:]
        spectrum_pred = y_pred[:, 1:]
        # --- 2. Spectrum 指标 (Sample-wise Average) ---
        sample_r2_list = [r2_score(spectrum_true[i], spectrum_pred[i]) for i in range(len(spectrum_true))]
        spectrum_r2_avg = np.mean(sample_r2_list)

        from sklearn.metrics.pairwise import cosine_similarity
        cos_sim_list = [cosine_similarity(spectrum_true[i].reshape(1, -1), spectrum_pred[i].reshape(1, -1))[0][0] for i in range(len(spectrum_true))]
        spectrum_cos_avg = np.mean(cos_sim_list)
        spectrum_mae = mean_absolute_error(spectrum_true, spectrum_pred)
        spectrum_mse = mean_squared_error(spectrum_true, spectrum_pred)

        logger.info(f"[Spectrum]  Sample-wise R²: {spectrum_r2_avg:.4f}")
        logger.info(f"[Spectrum]  Cosine Sim:     {spectrum_cos_avg:.4f}")
        logger.info(f"[Spectrum]  Global MAE:     {spectrum_mae:.4f}, Global MSE: {spectrum_mse:.4f}")
        
        logger.info("==============================================")
        # ========================================================
        
        with open(save_path, "wb") as f:
            pickle.dump({"log_outputs": log_outputs}, f)
        logger.info(f"✅ 推理结果已保存至: {save_path}")

    logger.info("✅ 全部推理完成！")
    return None


def cli_main():
    parser = options.get_validation_parser()
    options.add_model_args(parser)
    args = options.parse_args_and_arch(parser)
    distributed_utils.call_main(args, main)


if __name__ == "__main__":
    cli_main()
