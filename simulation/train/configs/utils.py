import os

def save_configs(process_name, config, flags, config_mapping, wandb_logger=None):
    if wandb_logger:
        config_lines = [f"EXPERIMENT ID={wandb_logger.experiment_id}\n\n"]
    else:
        config_lines = []

    config_lines.append("FLAGS\n")
    for k, v in flags.flag_values_dict().items():
        config_lines.append("{}={}\n".format(k, v)) #
    config_lines.append("\n\nCONFIG\n")
    for k, v in vars(config_mapping[flags.exp_name]).items(): # class values
        config_lines.append("{}={}\n".format(k, v))
    for k, v in vars(config).items():
        config_lines.append("{}={}\n".format(k, v)) # instance values

    if not os.path.exists(flags.checkpoint_path):
        os.makedirs(flags.checkpoint_path)
    with open(os.path.join(flags.checkpoint_path, f"config_{process_name}.txt"), "w") as f:
        f.writelines(config_lines)