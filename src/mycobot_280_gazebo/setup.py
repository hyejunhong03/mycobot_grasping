import os
from glob import glob

from setuptools import setup

package_name = 'mycobot_280_gazebo'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*')),
        # Only the built mesh, not make_cone_mesh.py that builds it -- a generator script
        # has nothing to do once the file it writes is checked in.
        (os.path.join('share', package_name, 'meshes'), glob('meshes/*.stl')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='hhj',
    maintainer_email='skku.boot2@gmail.com',
    description='Gazebo Classic simulation of the myCobot 280 M5 with the adaptive gripper.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'demo_motion = mycobot_280_gazebo.demo_motion:main',
            'go_home = mycobot_280_gazebo.go_home:main',
            'go_look = mycobot_280_gazebo.go_look:main',
            'grasp_attach = mycobot_280_gazebo.grasp_attach:main',
            'gripper = mycobot_280_gazebo.gripper:main',
            'gripper_coupler = mycobot_280_gazebo.gripper:coupler_main',
            'gripper_gap = mycobot_280_gazebo.gripper_gap:main',
            'object_detect = mycobot_280_gazebo.object_detect:main',
            'tabletop_detect = mycobot_280_gazebo.tabletop_detect:main',
            'grounded_detect = mycobot_280_gazebo.grounded_detect:main',
        ],
    },
)
