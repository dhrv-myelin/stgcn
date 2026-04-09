# Copyright (c) OpenMMLab. All rights reserved.

import time
import cv2
import mmcv
import numpy as np
import os
import os.path as osp
import shutil
import torch
import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pickle


from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from ultralytics.utils.plotting import Colors

from pyskl.apis import inference_recognizer, init_recognizer

FONTFACE = cv2.FONT_HERSHEY_DUPLEX
FONTSCALE = 0.75
FONTCOLOR = (0, 0, 0)
THICKNESS = 2
LINETYPE = 1

# === Static Args ===

VIDEOS_DIR = "./input/test_videos/"

OUTPUT_DIR = './output/'

CONFIG_PATH = 'configs/j.py'

CHECKPOINT_PATH = './test/stgcn_120cls_17kp.pth'

SKELETON_PATH = './test/coco_skeleton.txt'

DET_SCORE_THR = 0.7

LABEL_MAP_PATH = './test/labels.txt'

DEVICE = 'cpu'


def frame_extraction(video_path, target_fps=30):
    target_dir = osp.join('./tmp', osp.basename(osp.splitext(video_path)[0]))
    os.makedirs(target_dir, exist_ok=True)
    frame_tmpl = osp.join(target_dir, 'img_{:06d}.jpg')

    vid = cv2.VideoCapture(video_path)
    original_fps = vid.get(cv2.CAP_PROP_FPS)
    frame_interval = round(original_fps / target_fps)

    frame_paths, frames = [], []
    cnt = saved_cnt = 0
    success, frame = vid.read()
    while success:
        if cnt % frame_interval == 0:
            frame_path = frame_tmpl.format(saved_cnt + 1)
            cv2.imwrite(frame_path, frame)
            frame_paths.append(frame_path)
            frames.append(frame)
            saved_cnt += 1
        cnt += 1
        success, frame = vid.read()

    vid.release()
    return frame_paths, frames


def pose_inference(pose_model, frame_paths):
    ret = []
    predictions_for_viz = []
    print('Performing Human Pose Estimation for each frame')
    prog_bar = mmcv.ProgressBar(len(frame_paths))
    for f in frame_paths:
        det = pose_model.predict(source=f,
                                 conf=DET_SCORE_THR,
                                 imgsz=640,
                                 iou=0.8,
                                 task='pose',
                                 verbose=False)[0]
        boxes = det.boxes.xyxy.cpu().numpy() if det.boxes.xyxy is not None else []
        classes = det.boxes.cls.cpu().numpy() if det.boxes.cls is not None else []
        scores = det.boxes.conf.cpu().numpy() if det.boxes.conf is not None else []
        keypoints = det.keypoints.xy.cpu().numpy()[0] if det.keypoints.xy is not None else []
        norm_kpts = det.keypoints.xyn.cpu().numpy()[0] if det.keypoints.xyn is not None else []
        kpt_scores = det.keypoints.conf.cpu().numpy()[0] if det.keypoints.conf is not None else []

        predictions = {
            "boxes": boxes,
            "classes": classes,
            "box_scores": scores,
            "keypoints": keypoints,
            "normalized_keypoints": norm_kpts,
            "keypoint_scores": kpt_scores
        }
        predictions_for_viz.append(predictions)

        if len(boxes) == 0:
            ret.append([])
            prog_bar.update()
            continue

        if len(keypoints) > 0:
            keypoints = np.concatenate([keypoints, kpt_scores[..., None]], axis=1)
        pose = [{"bbox": boxes[0], "keypoints": keypoints}]
        ret.append(pose)

        prog_bar.update()
    return ret, predictions_for_viz


def dist_ske(ske1, ske2):
    dist = np.linalg.norm(ske1[:, :2] - ske2[:, :2], axis=1) * 2
    diff = np.abs(ske1[:, 2] - ske2[:, 2])
    return np.sum(np.maximum(dist, diff))


def pose_tracking(pose_results, max_tracks=2, thre=10):
    tracks, num_tracks = [], 0
    num_joints = None
    for idx, poses in enumerate(pose_results):
        if not poses:
            continue
        if num_joints is None:
            num_joints = poses[0].shape[0]
        track_proposals = [t for t in tracks if t['data'][-1][0] > idx - thre]
        n, m = len(track_proposals), len(poses)
        scores = np.zeros((n, m))
        for i in range(n):
            for j in range(m):
                scores[i][j] = dist_ske(track_proposals[i]['data'][-1][1], poses[j])

        row, col = linear_sum_assignment(scores)
        for r, c in zip(row, col):
            track_proposals[r]['data'].append((idx, poses[c]))
        if m > n:
            for j in range(m):
                if j not in col:
                    num_tracks += 1
                    tracks.append({'track_id': num_tracks, 'data': [(idx, poses[j])]})
    tracks.sort(key=lambda x: -len(x['data']))
    result = np.zeros((max_tracks, len(pose_results), num_joints, 3), dtype=np.float16)
    for i, track in enumerate(tracks[:max_tracks]):
        for idx, pose in track['data']:
            result[i, idx] = pose
    return result[..., :2], result[..., 2]






def main():
    with open(SKELETON_PATH, "r") as f:
        skeleton = json.load(f)

    for filename in os.listdir(VIDEOS_DIR):

        VIDEO_PATH = os.path.join(VIDEOS_DIR,filename)
        if os.path.isfile(VIDEO_PATH):
            print(f"File: {filename}")


        frame_paths, original_frames = frame_extraction(VIDEO_PATH, target_fps=30)
        h, w, _ = original_frames[0].shape
        num_frame = len(frame_paths)

        config = mmcv.Config.fromfile(CONFIG_PATH)


        print("[INFO] Loading model...")
        model = init_recognizer(config, CHECKPOINT_PATH, DEVICE)
        label_map = [x.strip() for x in open(LABEL_MAP_PATH).readlines()]

        pose_model = YOLO('yolov8m-pose.pt')

        # pose_model = YOLO(POSE_CHECKPOINT)



        pose_cache_path = os.path.join(OUTPUT_DIR + 'pickles', os.path.splitext(filename)[0] + '_poses.pkl')

        if os.path.exists(pose_cache_path):
            print(f"[INFO] Loading cached pose results from {pose_cache_path}...")
            with open(pose_cache_path, 'rb') as f:
                pose_results, predictions_for_viz = pickle.load(f)
        else:
            print("[INFO] Running pose estimation...")
            start_pose = time.time()
            pose_results, predictions_for_viz = pose_inference(pose_model, frame_paths)
            end_pose = time.time()
            pose_estimation_time = end_pose - start_pose
            print(f"[TIMING] Pose estimation took {pose_estimation_time:.2f} seconds")

            with open(pose_cache_path, 'wb') as f:
                pickle.dump((pose_results, predictions_for_viz), f)

        torch.cuda.empty_cache()

        fake_anno = dict(
            frame_dir='',
            label=-1,
            img_shape=(h, w),
            original_shape=(h, w),
            modality='Pose',
        )

        clip_len = 64
        inference_interval = 3
        inference_times = []
        predictions_by_frame = {}

        for i, frame in enumerate(original_frames):
            if i + 1 < clip_len:
                continue
            if (i + 1 - clip_len) % inference_interval != 0:
                continue

            pose_results_slice = pose_results[i + 1 - clip_len : i + 1]
            assert len(pose_results_slice) == clip_len

            tracking_inputs = [[pose['keypoints'] for pose in poses] for poses in pose_results_slice]
            keypoint, keypoint_score = pose_tracking(tracking_inputs, max_tracks=2) #GCN_nperson

            fake_anno['keypoint'] = keypoint
            fake_anno['keypoint_score'] = keypoint_score
            fake_anno['start_index'] = 0
            fake_anno['total_frames'] = clip_len

            start_inf = time.time()
            results = inference_recognizer(model, fake_anno)
            end_inf = time.time()

            inference_time = end_inf - start_inf
            inference_times.append(inference_time)

            action_label = label_map[results[0][0]]
            predictions_by_frame[i] = (action_label, inference_time)


        # === Setup VideoWriter ===
        h, w, _ = original_frames[0].shape
        output_filename = os.path.splitext(filename)[0] + '_labeled.mp4'
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        fps = 30
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_video = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        print(f"[INFO] Saving video with action labels to {output_path}...")

        for i, frame in enumerate(original_frames):
            frame_disp = frame.copy()

            if i in predictions_by_frame:
                action_label, inf_time = predictions_by_frame[i]
                cv2.putText(frame_disp, f"Action: {action_label}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame_disp, f"Inference: {inf_time:.3f} sec", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            out_video.write(frame_disp)

        out_video.release()
        print("[INFO] Video saved successfully.")
        # === Timing Summary ===
        if inference_times:
            avg_inf = sum(inference_times) / len(inference_times)
            # buffer_delay = clip_len / 30  # 30 fps
            # total_delay = buffer_delay + avg_inf

            print("\n=== Timing Summary ===")
            print(f"Average ST-GCN inference time: {avg_inf:.3f} sec")
            print("=======================")

        tmp_frame_dir = osp.dirname(frame_paths[0])
        shutil.rmtree(tmp_frame_dir)





if __name__ == '__main__':
    main()
