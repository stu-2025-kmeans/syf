from torchvision import transforms
from torchvision import datasets
from torch.utils.data import DataLoader

if __name__ == '__main__':
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor()
    ])
    train_dataset = datasets.MNIST(root='./data/mnist/train', train=True,
                                   transform=transform, download=True)
    test_dataset = datasets.MNIST(root='./data/mnist/test', train=False,
                                  transform=transform, download=True)

    print("train_dataset length: ", len(train_dataset))
    print("test_dataset length: ", len(test_dataset))

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    print("train_loader length: ", len(train_loader))

    for batch_idx, (data, label) in enumerate(train_loader):
        if batch_idx == 3:
            break
        print("batch_idx: ", batch_idx)
        print("data.shape: ", data.shape)
        print("label: ", label.shape)
        print(label)
