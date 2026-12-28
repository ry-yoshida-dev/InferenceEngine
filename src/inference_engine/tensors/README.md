# tensors

## Overview

Tensor building blocks shared by the runtimes and the pipelines of task packages: moving values between the host and a device with as few waits as possible, and describing packed tensors there.

## Components

| Component | Description |
| --------- | ----------- |
| [host_uploader.py](./host_uploader.py) | `HostUploader`: copies of arrays, numbers and tensors to a device through memory staged for it. |
| [host_downloader.py](./host_downloader.py) | `HostDownloader`: copies of several tensors to the host in one transfer. |
| [device_constant.py](./device_constant.py) | `DeviceConstant`: a constant uploaded once per device and element type. |
| [widest_float_dtype.py](./widest_float_dtype.py) | `widest_float_dtype`: `float64`, or `float32` on MPS, which has no `float64`. |
| [row_groups.py](./row_groups.py) | `TensorRowGroups`: the division of packed tensors into groups of rows, the counterpart of `array_utility.RowGroups`. |

## Examples

```python
device = placement.device
boxes = HostUploader.tensor(boxes_array, widest_float_dtype(device), device)
mean = DeviceConstant((123.675, 116.28, 103.53), (1, 3, 1, 1))  # kept by its owner
pixels = pixels - mean.on(device, torch.float32)

image_indices, columns = is_valid.nonzero(as_tuple=True)  # padded detections, shape (B, K)
detections = TensorRowGroups.from_group_indices(image_indices, group_count=batch_size)
rows, people = detections.select(class_indices == person)  # every image stays, possibly empty
people.group_indices  # the image of each person, for roi_align
people.to_row_groups()  # array_utility.RowGroups on the host
```
