#------------------------------------------------------------------------------
# This script receives video from the HoloLens front RGB camera and plays it.
# The camera supports various resolutions and framerates. See
# https://github.com/jdibenes/hl2ss/blob/main/etc/pv_configurations.txt
# for a list of supported formats. The default configuration is 1080p 30 FPS. 
# The stream supports three operating modes: 0) video, 1) video + camera pose, 
# 2) query calibration (single transfer).
# Press esc to stop.
#------------------------------------------------------------------------------

import ml2ss.ml2ss as ml2ss
import ml2ss.ml2ss_lnm as ml2ss_lnm
import struct
import ml2ss.ml2ss_3dcv as ml2ss_3dcv
import ml2ss.ml2ss_mp as ml2ss_mp
import ml2ss.ml2ss_mx as ml2ss_mx
import cv2
import numpy as np

ML2_IP = "192.168.42.129"  # <-- change this to your Magic Leap 2's IP
DEPTH_PORT = 50_000
RGB_PORT = 50_001     # <-- must match the port in your C++ server


# Operating mode
# 0: video
# 1: video + camera pose
# 2: query calibration (single transfer)
mode = ml2ss.StreamMode.MODE_1

# Enable Mixed Reality Capture (Holograms)
enable_mrc = False

# Enable Shared Capture
# If another program is already using the PV camera, you can still stream it by
# enabling shared mode, however you cannot change the resolution and framerate
shared = False

# Camera parameters
# Ignore
width     = 1920
height    = 1080
framerate = 30

# Video encoding profile and bitrate (None = default)
profile_rgb = ml2ss.VideoProfile.H264_MAIN
bitrate = 10

profile_depth = ml2ss.DepthProfile.SEMI_RAW

### RGB intrinsics/distortion
# intrinsics focal_length=(504.1536, 504.0500)
# principal_point=(318.4789, 242.5320) fov_deg=75.0721
# [k1, k2, p1, p2, k3]=(0.10244775, -0.36394250, 0.00038877, 0.00057005, 0.38193300)

### Depth Camera
# f = 366.1335
# cx = 265.6063
# cy = 237.7474
# k1=-0.0867
# k2=-0.0246
# p1=0.0
# p2=0.0006
# k3=-0.0035


# Decoded format
# Options include:
# 'bgr24'
# 'rgb24'
# 'bgra'
# 'rgba'
# 'gray8'
decoded_format = 'bgr24'

#------------------------------------------------------------------------------

# when frames rates highly mismatched:
    #for SIMD packed depth, 1280×720 rgb at 15fps
    #True: a bit of a lag in both frames, depth data finishes faster
    #False: depth camera very fast, but rgb camera lags behind

def main():

    sink_rgb = ml2ss_mp.stream(ml2ss_lnm.ml_rx_cv(ML2_IP, RGB_PORT, mode=mode, width=width, height=height, framerate=framerate, profile=profile_rgb, bitrate=bitrate, decoded_format=decoded_format))
    sink_depth = ml2ss_mp.stream(ml2ss_lnm.ml_rx_rm_depth_sr(ML2_IP, DEPTH_PORT, mode=mode, profile=profile_depth))

    sink_rgb.open()
    sink_depth.open()

    rgb_anchor = False

    num_frames = 500
    rgb_frames = np.empty((720,1280,3,num_frames),dtype=np.uint8)
    rgb_poses = np.empty((4,4,num_frames),dtype=np.float32)
    depth_frames = np.empty((480,544,num_frames),dtype=np.float32)
    depth_poses = np.empty((4,4,num_frames),dtype=np.float32)
    frame_idx = 0

    while (True):
        if rgb_anchor:
            _, data_rgb = sink_rgb.get_most_recent_frame()
            if (data_rgb is None): 
                continue

            _, data_depth = sink_depth.get_nearest(data_rgb.timestamp)
            if (data_depth is None):
                continue
            
        else:
            _, data_depth = sink_depth.get_most_recent_frame()
            if (data_depth is None): 
                continue

            _, data_rgb = sink_rgb.get_nearest(data_depth.timestamp)
            if (data_rgb is None):
                continue

        print(data_depth.pose)
        print(data_rgb.pose)
        print(
            "rgb:", data_rgb.timestamp,
            "depth:", data_depth.timestamp,
            "delta rgb-depth:", data_rgb.timestamp - data_depth.timestamp
        )

        if frame_idx < num_frames:
            rgb_frames[:,:,:,frame_idx] = data_rgb.payload.image
            rgb_poses[:,:,frame_idx] = data_rgb.pose
            depth_frames[:,:,frame_idx] = data_depth.payload.depth
            depth_poses[:,:,frame_idx] = data_depth.pose
        
            frame_idx += 1
            if frame_idx == num_frames:
                np.save("filtered_rgb_depth_data/rgb_frames.npy",rgb_frames)
                np.save("filtered_rgb_depth_data/rgb_poses.npy",rgb_poses)
                np.save("filtered_rgb_depth_data/depth_frames.npy",depth_frames)
                np.save("filtered_rgb_depth_data/depth_poses.npy",depth_poses)
                frame_idx+=1
            print(frame_idx)


        cv2.imshow("Video", data_rgb.payload.image)
        cv2.imshow('Depth', ml2ss_3dcv.rm_depth_colormap(data_depth.payload.depth, 1)) # Scaled for visibility

        cv2.waitKey(1)


if __name__ == "__main__":
    main()

