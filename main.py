from scripts.train import train

if __name__ == "__main__":
    # Edit path to your preprocessed samples file if needed
    train(samples_path="samples.npy", batch_size=16, epochs=20, lr=1e-3)
