import textwrap

import torch
import torchvision

from src.constants import CUDA_DEVICE_TYPE

LABEL_WIDTH = 15
VALUE_WIDTH = 24


def print_table(r: list) -> None:

    border = f"+-{'-' * LABEL_WIDTH}-+-{'-' * VALUE_WIDTH}-+"

    print(border)
    print(f"| {'Check':<{LABEL_WIDTH}} | {'Result':<{VALUE_WIDTH}} |")
    print(border)

    for label, value in r:

        lines = textwrap.wrap(str(value), VALUE_WIDTH) or [""]

        for index, line in enumerate(lines):
            row_label = label if index == 0 else ""
            print(f"| {row_label:<{LABEL_WIDTH}} | {line:<{VALUE_WIDTH}} |")

    print(border)


rows = [
    ("PyTorch", torch.__version__),
    ("Torchvision", torchvision.__version__),
    ("CUDA runtime", torch.version.cuda or "N/A"),
    ("CUDA available", torch.cuda.is_available())
]

if torch.cuda.is_available():

    rows.append(("GPU", torch.cuda.get_device_name(0)))

    x = torch.randn(4096, 4096, device=CUDA_DEVICE_TYPE)
    y = torch.randn(4096, 4096, device=CUDA_DEVICE_TYPE)
    z = x @ y
    torch.cuda.synchronize()

    rows.extend([
        ("GPU computation", "success"),
        ("Output shape", z.shape)
    ])

else:
    rows.extend([
        ("GPU", "not available"),
        ("GPU computation", "not run"),
        ("Output shape", "N/A")
    ])

print_table(r=rows)
