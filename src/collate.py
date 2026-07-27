import torch


def ocr_collate(batch):

    images = []
    labels = []
    target_lengths = []

    for image, label in batch:

        images.append(image)

        labels.extend(label)

        target_lengths.append(len(label))

    images = torch.stack(images)

    labels = torch.tensor(
        labels,
        dtype=torch.long
    )

    target_lengths = torch.tensor(
        target_lengths,
        dtype=torch.long
    )

    return images, labels, target_lengths