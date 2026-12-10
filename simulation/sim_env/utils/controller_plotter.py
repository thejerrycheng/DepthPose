import matplotlib.pyplot as plt

def plot_logged_data(controller):
    fig, axs = plt.subplots(2, 3, figsize=(12, 5))

    axs[0, 0].plot([p[0] for p in controller.ee_true_position], color="green")
    axs[0, 0].plot([p[0] for p in controller.target_position_10hz], color="orange")
    axs[0, 0].plot([p[0] for p in controller.interpolated_target_position_1khz], color="red")
    axs[0, 0].plot([p[0] for p in controller.clipped_target_position_1khz], color="blue")

    axs[0, 1].plot([p[1] for p in controller.ee_true_position], color="green")
    axs[0, 1].plot([p[1] for p in controller.target_position_10hz], color="orange")
    axs[0, 1].plot([p[1] for p in controller.interpolated_target_position_1khz], color="red")
    axs[0, 1].plot([p[1] for p in controller.clipped_target_position_1khz], color="blue")

    axs[0, 2].plot([p[2] for p in controller.ee_true_position], color="green")
    axs[0, 2].plot([p[2] for p in controller.target_position_10hz], color="orange")
    axs[0, 2].plot([p[2] for p in controller.interpolated_target_position_1khz], color="red")
    axs[0, 2].plot([p[2] for p in controller.clipped_target_position_1khz], color="blue")

    axs[1, 0].plot([p[0] for p in controller.ee_true_orientation], color="green")
    axs[1, 0].plot([p[0] for p in controller.target_orientation_10hz], color="orange")
    axs[1, 0].plot([p[0] for p in controller.interpolated_target_orientation_1khz], color="red")
    axs[1, 0].plot([p[0] for p in controller.clipped_target_orientation_1khz], color="blue")

    axs[1, 1].plot([p[1] for p in controller.ee_true_orientation], color="green")
    axs[1, 1].plot([p[1] for p in controller.target_orientation_10hz], color="orange")
    axs[1, 1].plot([p[1] for p in controller.interpolated_target_orientation_1khz], color="red")
    axs[1, 1].plot([p[1] for p in controller.clipped_target_orientation_1khz], color="blue")

    axs[1, 2].plot([p[2] for p in controller.ee_true_orientation], color="green")
    axs[1, 2].plot([p[2] for p in controller.target_orientation_10hz], color="orange")
    axs[1, 2].plot([p[2] for p in controller.interpolated_target_orientation_1khz], color="red")
    axs[1, 2].plot([p[2] for p in controller.clipped_target_orientation_1khz], color="blue")

    plt.show()