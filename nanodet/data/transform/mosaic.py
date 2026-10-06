import random
import numpy as np
import cv2
from typing import List, Tuple, Dict


class Mosaic:
    """Mosaic data augmentation - combines 4 images into a single image.

    This implementation follows the YOLOv5 style mosaic augmentation.

    Args:
        prob (float): Probability of applying mosaic augmentation. Default: 0.5.
        input_size (Tuple[int, int]): Target output size (width, height).
    """

    def __init__(self, prob: float = 0.5, input_size: Tuple[int, int] = (640, 640)):
        self.prob = prob
        self.input_size = input_size

    def __call__(
        self,
        dataset,
        meta: Dict,
        idx: int,
        input_size: Tuple[int, int]
    ) -> Dict:
        """Apply mosaic augmentation.

        Args:
            dataset: The dataset object to load images from.
            meta: Metadata dict of the current image.
            idx: Current image index.
            input_size: Target output size (width, height).

        Returns:
            Dict: Merged metadata dict with mosaic image.
        """
        if random.random() > self.prob:
            return meta

        # Get indices of 3 other random images
        indices = [idx]
        for _ in range(3):
            indices.append(random.randint(0, len(dataset) - 1))

        # Load all 4 images and their annotations
        img_list = []
        bboxes_list = []
        labels_list = []

        for i in indices:
            if i == idx:
                # Use current meta data
                img_list.append(meta["img"])
                bboxes_list.append(meta.get("gt_bboxes", np.zeros((0, 4), dtype=np.float32)))
                labels_list.append(meta.get("gt_labels", np.array([], dtype=np.int64)))
            else:
                # Load from dataset
                other_meta = dataset._get_single_item(i)
                if other_meta is None:
                    # Fallback to current meta if loading fails
                    return meta
                img_list.append(other_meta["img"])
                bboxes_list.append(other_meta.get("gt_bboxes", np.zeros((0, 4), dtype=np.float32)))
                labels_list.append(other_meta.get("gt_labels", np.array([], dtype=np.int64)))

        # Create mosaic
        mosaic_meta = self._create_mosaic(
            img_list, bboxes_list, labels_list, input_size
        )

        return mosaic_meta

    def _create_mosaic(
        self,
        img_list: List[np.ndarray],
        bboxes_list: List[np.ndarray],
        labels_list: List[np.ndarray],
        input_size: Tuple[int, int]
    ) -> Dict:
        """Create mosaic from 4 images following YOLOv5 implementation.

        Args:
            img_list: List of 4 images (can be different sizes).
            bboxes_list: List of 4 bbox arrays.
            labels_list: List of 4 label arrays.
            input_size: Target output size (width, height).

        Returns:
            Dict: Merged metadata dict.
        """
        target_w, target_h = input_size

        # Create mosaic canvas (2x target size)
        mosaic_h = target_h * 2
        mosaic_w = target_w * 2
        mosaic_img = np.full((mosaic_h, mosaic_w, 3), 114, dtype=np.uint8)

        # Random center point for placing images
        center_x = random.randint(target_w // 2, target_w + target_w // 2)
        center_y = random.randint(target_h // 2, target_h + target_h // 2)

        # Place 4 images in the mosaic
        # Positions: top-left, top-right, bottom-left, bottom-right
        merge_bboxes = []
        merge_labels = []

        # Define placement regions for each image
        # (target_x1, target_y1, target_x2, target_y2) for mosaic canvas
        # (src_x1, src_y1, src_x2, src_y2) for source image
        placements = [
            # Top-left: image placed to the left and above center
            (0, 0, center_x, center_y),
            # Top-right: image placed to the right and above center
            (center_x, 0, mosaic_w, center_y),
            # Bottom-left: image placed to the left and below center
            (0, center_y, center_x, mosaic_h),
            # Bottom-right: image placed to the right and below center
            (center_x, center_y, mosaic_w, mosaic_h),
        ]

        for i, (img, bboxes, labels) in enumerate(zip(img_list, bboxes_list, labels_list)):
            h, w = img.shape[:2]

            # Target region on mosaic canvas
            tx1, ty1, tx2, ty2 = placements[i]
            tw = tx2 - tx1  # Target width
            th = ty2 - ty1  # Target height

            # Calculate source region (resize to fit target region)
            # Resize image to fit the target region while maintaining aspect ratio
            scale = min(tw / w, th / h)
            new_w = int(w * scale)
            new_h = int(h * scale)

            # Resize image
            if scale != 1:
                resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            else:
                resized_img = img

            # Calculate actual placement position (center-aligned in target region)
            # Place from bottom-right corner for top-left, etc.
            if i == 0:  # Top-left: align to bottom-right of the region
                place_x = tx2 - new_w
                place_y = ty2 - new_h
            elif i == 1:  # Top-right: align to bottom-left of the region
                place_x = tx1
                place_y = ty2 - new_h
            elif i == 2:  # Bottom-left: align to top-right of the region
                place_x = tx2 - new_w
                place_y = ty1
            else:  # Bottom-right: align to top-left of the region
                place_x = tx1
                place_y = ty1

            # Place image on mosaic canvas
            mosaic_img[place_y:place_y + new_h, place_x:place_x + new_w] = resized_img

            # Adjust bboxes according to resize and placement
            if len(bboxes) > 0:
                # Scale bboxes
                new_bboxes = bboxes.copy().astype(np.float32)
                new_bboxes[:, [0, 2]] = bboxes[:, [0, 2]] * scale + place_x
                new_bboxes[:, [1, 3]] = bboxes[:, [1, 3]] * scale + place_y

                merge_bboxes.append(new_bboxes)
                merge_labels.append(labels)

        # Concatenate all bboxes and labels
        if merge_bboxes:
            gt_bboxes = np.concatenate(merge_bboxes, axis=0).astype(np.float32)
            gt_labels = np.concatenate(merge_labels, axis=0).astype(np.int64)
        else:
            gt_bboxes = np.zeros((0, 4), dtype=np.float32)
            gt_labels = np.array([], dtype=np.int64)

        # Random crop from mosaic (similar to YOLOv5)
        # Crop from the center region
        crop_x = random.randint(0, mosaic_w - target_w)
        crop_y = random.randint(0, mosaic_h - target_h)

        # Crop image
        mosaic_img = mosaic_img[crop_y:crop_y + target_h, crop_x:crop_x + target_w]

        # Adjust bboxes according to crop
        if len(gt_bboxes) > 0:
            gt_bboxes[:, [0, 2]] -= crop_x
            gt_bboxes[:, [1, 3]] -= crop_y

            # Clip to image boundaries
            gt_bboxes[:, [0, 2]] = gt_bboxes[:, [0, 2]].clip(0, target_w)
            gt_bboxes[:, [1, 3]] = gt_bboxes[:, [1, 3]].clip(0, target_h)

            # Filter valid bboxes (must have area > 0)
            valid_mask = (gt_bboxes[:, 2] > gt_bboxes[:, 0]) & \
                         (gt_bboxes[:, 3] > gt_bboxes[:, 1])
            gt_bboxes = gt_bboxes[valid_mask]
            gt_labels = gt_labels[valid_mask]

        # Create metadata
        mosaic_meta = {
            "img": mosaic_img,
            "img_info": {
                "height": target_h,
                "width": target_w,
                "id": -1,  # Mosaic image has no specific id
                "file_name": "mosaic.jpg"
            },
            "gt_bboxes": gt_bboxes,
            "gt_labels": gt_labels,
        }
        # print(111111111111111111111111)
        return mosaic_meta


class Mosaic9:
    """Mosaic9 data augmentation - combines 9 images into a single image.

    This is an extended version of Mosaic that uses a 3x3 grid layout.

    Args:
        prob (float): Probability of applying mosaic9 augmentation. Default: 0.5.
        input_size (Tuple[int, int]): Target output size (width, height).
    """

    def __init__(self, prob: float = 0.5, input_size: Tuple[int, int] = (640, 640)):
        self.prob = prob
        self.input_size = input_size

    def __call__(
        self,
        dataset,
        meta: Dict,
        idx: int,
        input_size: Tuple[int, int]
    ) -> Dict:
        """Apply mosaic9 augmentation."""
        if random.random() > self.prob:
            return meta

        # Get indices of 8 other random images
        indices = [idx]
        for _ in range(8):
            indices.append(random.randint(0, len(dataset) - 1))

        # Load all 9 images and their annotations
        img_list = []
        bboxes_list = []
        labels_list = []

        for i in indices:
            if i == idx:
                img_list.append(meta["img"])
                bboxes_list.append(meta.get("gt_bboxes", np.zeros((0, 4), dtype=np.float32)))
                labels_list.append(meta.get("gt_labels", np.array([], dtype=np.int64)))
            else:
                other_meta = dataset._get_single_item(i)
                if other_meta is None:
                    return meta
                img_list.append(other_meta["img"])
                bboxes_list.append(other_meta.get("gt_bboxes", np.zeros((0, 4), dtype=np.float32)))
                labels_list.append(other_meta.get("gt_labels", np.array([], dtype=np.int64)))

        # Create mosaic9
        mosaic_meta = self._create_mosaic9(
            img_list, bboxes_list, labels_list, input_size
        )
        
        return mosaic_meta

    def _create_mosaic9(
        self,
        img_list: List[np.ndarray],
        bboxes_list: List[np.ndarray],
        labels_list: List[np.ndarray],
        input_size: Tuple[int, int]
    ) -> Dict:
        """Create mosaic9 from 9 images in 3x3 grid following YOLOv5 style."""
        target_w, target_h = input_size

        # Create mosaic canvas (3x target size)
        mosaic_h = target_h * 3
        mosaic_w = target_w * 3
        mosaic_img = np.full((mosaic_h, mosaic_w, 3), 114, dtype=np.uint8)

        merge_bboxes = []
        merge_labels = []

        # Calculate grid cell size
        cell_w = mosaic_w // 3
        cell_h = mosaic_h // 3

        for i, (img, bboxes, labels) in enumerate(zip(img_list, bboxes_list, labels_list)):
            row = i // 3
            col = i % 3

            h, w = img.shape[:2]

            # Target cell position
            tx1 = col * cell_w
            ty1 = row * cell_h
            tx2 = (col + 1) * cell_w
            ty2 = (row + 1) * cell_h
            tw = tx2 - tx1
            th = ty2 - ty1

            # Resize image to fit cell while maintaining aspect ratio
            scale = min(tw / w, th / h)
            new_w = int(w * scale)
            new_h = int(h * scale)

            if scale != 1:
                resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            else:
                resized_img = img

            # Center-align in cell
            place_x = tx1 + (tw - new_w) // 2
            place_y = ty1 + (th - new_h) // 2

            # Place image
            mosaic_img[place_y:place_y + new_h, place_x:place_x + new_w] = resized_img

            # Adjust bboxes
            if len(bboxes) > 0:
                new_bboxes = bboxes.copy().astype(np.float32)
                new_bboxes[:, [0, 2]] = bboxes[:, [0, 2]] * scale + place_x
                new_bboxes[:, [1, 3]] = bboxes[:, [1, 3]] * scale + place_y

                merge_bboxes.append(new_bboxes)
                merge_labels.append(labels)

        # Concatenate bboxes and labels
        if merge_bboxes:
            gt_bboxes = np.concatenate(merge_bboxes, axis=0).astype(np.float32)
            gt_labels = np.concatenate(merge_labels, axis=0).astype(np.int64)
        else:
            gt_bboxes = np.zeros((0, 4), dtype=np.float32)
            gt_labels = np.array([], dtype=np.int64)

        # Random crop from mosaic center region
        crop_x = random.randint(target_w, mosaic_w - target_w)
        crop_y = random.randint(target_h, mosaic_h - target_h)

        # Crop image
        mosaic_img = mosaic_img[crop_y:crop_y + target_h, crop_x:crop_x + target_w]

        # Adjust bboxes
        if len(gt_bboxes) > 0:
            gt_bboxes[:, [0, 2]] -= crop_x
            gt_bboxes[:, [1, 3]] -= crop_y

            gt_bboxes[:, [0, 2]] = gt_bboxes[:, [0, 2]].clip(0, target_w)
            gt_bboxes[:, [1, 3]] = gt_bboxes[:, [1, 3]].clip(0, target_h)

            valid_mask = (gt_bboxes[:, 2] > gt_bboxes[:, 0]) & \
                         (gt_bboxes[:, 3] > gt_bboxes[:, 1])
            gt_bboxes = gt_bboxes[valid_mask]
            gt_labels = gt_labels[valid_mask]

        mosaic_meta = {
            "img": mosaic_img,
            "img_info": {
                "height": target_h,
                "width": target_w,
                "id": -1,
                "file_name": "mosaic9.jpg"
            },
            "gt_bboxes": gt_bboxes,
            "gt_labels": gt_labels,
        }

        return mosaic_meta