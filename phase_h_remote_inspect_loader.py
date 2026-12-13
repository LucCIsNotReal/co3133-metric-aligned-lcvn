import torch
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments


class TinyDataset(Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, index):
        return {"value": index}


class TinyModel(torch.nn.Module):
    def forward(self, value):
        return torch.tensor(0.0, requires_grad=True)


args = TrainingArguments(
    output_dir="/content/tiny_trainer",
    per_device_train_batch_size=2,
    report_to=[],
)
trainer = Trainer(
    model=TinyModel(),
    args=args,
    train_dataset=TinyDataset(),
    data_collator=lambda features: features,
)
loader = trainer.get_train_dataloader()
print("loader", type(loader))
print("dataset", type(loader.dataset))
print("sampler", type(loader.sampler))
print("batch_sampler", type(loader.batch_sampler))
print("batch_size", loader.batch_size)
print("collate", type(loader.collate_fn))
print("sampler head", list(loader.sampler)[:8])
print("item0", loader.dataset[0])
