"""Five-condition headless pilot. Checks installed controller interpolation first."""
import argparse,json
from pathlib import Path
import rclpy
from rcl_interfaces.srv import GetParameters
from gen_eval import run,A


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['C1','C2','C3','C3b','C3bR1']);a=p.parse_args()
    rclpy.init(args=[])
    node=rclpy.create_node('connection_controller_preflight')
    report={}
    try:
        for controller in ['arm_controller','gripper_trajectory_controller']:
            client=node.create_client(GetParameters,f'/{controller}/get_parameters')
            if not client.wait_for_service(timeout_sec=15):raise RuntimeError('Controller parameters unavailable')
            future=client.call_async(GetParameters.Request(names=['interpolation_method','open_loop_control']))
            rclpy.spin_until_future_complete(node,future,timeout_sec=5)
            if not future.done() or future.exception():raise RuntimeError('Controller parameter read failed')
            vals=future.result().values
            if vals[0].string_value!='splines':raise RuntimeError('Cubic spline controller required')
            report[controller]=dict(interpolation_method=vals[0].string_value,open_loop_control=vals[1].bool_value)
        out=A/('e4_c3b_r1_20261125' if a.mode=='C3bR1' else 'e4_c3b_20261125' if a.mode=='C3b' else 'e4_c3_20261125' if a.mode=='C3' else 'e4_connection_20261125');out.mkdir(exist_ok=True)
        (out/f'{a.mode}_controllers.json').write_text(json.dumps(report,indent=2))
    finally:node.destroy_node()
    try:
        run(argparse.Namespace(root=out/'evaluation',variant=a.mode,connection=a.mode,
            k=8,te=False,te_m=.01,tolerance=.005,set=['base','scenes','unseen'],
            conditions=['S0','S1','G04_trained','U3_y_minus10','S2'],
            models=[f'E4_s43={A}/e4_combined_20261124/models/E4_s43/step_24000.pt']))
    finally:rclpy.shutdown()


if __name__=='__main__':main()
