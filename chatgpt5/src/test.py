from data_loader import get_data_loaders

train_loader, val_loader = get_data_loaders("/app/data", batch_size=16)

images, labels = next(iter(train_loader))
print(images.shape, labels.shape)