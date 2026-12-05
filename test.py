from model import Network
from torchvision import transforms
from torchvision import datasets
import torch

if __name__ == '__main__':
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor()
    ])
    test_dataset = datasets.MNIST('./data/test', train=False, transform=transform, download=True)
    print("test_dataset length: ", len(test_dataset))

    model = Network()
    model.load_state_dict(torch.load('mnist.pth'))

    right = 0
    for i, (x, y) in enumerate(test_dataset):
        output = model(x)
        predict = output.argmax(1).item()
        if predict == y:
            right += 1
        else:
            print(f"wrong case: predict = {predict} y = {y} ")

    sample_num = len(test_dataset)
    acc = right * 1.0 / sample_num
    print("test accuracy = %d / %d = %.3lf" % (right, sample_num, acc))
