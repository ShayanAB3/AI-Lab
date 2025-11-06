import matplotlib.pyplot as plt

def show_plot_trainning_and_validation(losses,vlosses):
        # Create a range of epochs for x-axis
    epochs = range(1, len(losses) + 1)

    # Plot training and validation losses on the same graph
    plt.plot(epochs, losses, label='Training Loss')
    plt.plot(epochs, vlosses, label='Validation Loss')

    # Add labels and title
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Losses over Epochs')

    # Add legend
    plt.legend()

    # Show the plot
    plt.show()