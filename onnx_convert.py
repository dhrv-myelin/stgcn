
import argparse
import mmcv
import torch
import json

from pyskl.apis import init_recognizer



class RecognizerGCNWrapper(torch.nn.Module):
    def __init__(self, recognizer):
        super().__init__()
        self.recognizer = recognizer

    def forward(self, x):
        # x shape: (N, M, T, V, C) — keep it as 5D
        # Backbone expects 5D: (N, M, T, V, C)
        x = self.recognizer.backbone(x)  # Skip reshape in forward_test
        cls_score = self.recognizer.cls_head(x)
        return cls_score

def parse_args():
    parser = argparse.ArgumentParser(description='PoseC3D demo')

    parser.add_argument(
        '--config',
        default='./configs/j.py',
        help='skeleton action recognition config file path')
    
    parser.add_argument(
        '--checkpoint',
        default=
        './test/stgcn_10cls_17kp.pth',
        help='skeleton action recognition checkpoint file/url')

    

    parser.add_argument('--label-map',
                        default='tools/data/label_map/nturgbd_120.txt',
                        help='label map file')
    
    parser.add_argument('--device',
                        type=str,
                        default='cpu',
                        help='CPU/CUDA device option')

    args = parser.parse_args()
    return args






def main():
    args = parse_args()

    config = mmcv.Config.fromfile(args.config)
    config.data.test.pipeline = [
        x for x in config.data.test.pipeline if x['type'] != 'DecompressPose'
    ]

    # Are we using GCN for Infernece?
    GCN_flag = 'GCN' in config.model.type
    GCN_nperson = None
    if GCN_flag:
        format_op = [
            op for op in config.data.test.pipeline
            if op['type'] == 'FormatGCNInput'
        ][0]
        # We will set the default value of GCN_nperson to 2, which is
        # the default arg of FormatGCNInput
        GCN_nperson = format_op.get('num_person', 2)

    model = init_recognizer(config, args.checkpoint, args.device)
    wrapped_model = RecognizerGCNWrapper(model).to(args.device)

    # torch.save(model.state_dict(), 'stgcn_saved.pth')

    dummy_input = torch.randn(1, 2, 64, 17, 2).to(args.device)
    
    torch.onnx.export(
        wrapped_model,
        dummy_input,
        'stgcn_model_coco.onnx',
        input_names=['input'],
        output_names=['output'],
        opset_version=13,
        # dynamic_axes={
        #     "input": {
        #         0: "batch_size",     # batch dimension
        #         2: "num_frames"      # time dimension
        #     },
        #     "output": {
        #         0: "batch_size"
        #     }
        # }

    )
    
    print("Exported ST-GCN to ONNX successfully!")




if __name__ == '__main__':
    main()
