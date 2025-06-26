from setuptools import find_packages, setup

package_name = 'habitat_bridge'

setup(
    name=package_name,
    version='0.0.2',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools', 'rclpy'],
    zip_safe=True,
    maintainer='Yifan Lin',
    maintainer_email='i.lin@mail.utoronto.ca',
    description='Habitat Sim and Habitat Lab ROS bridge for vision-language navigation',
    license='MIT',
    entry_points={
        'console_scripts': [
            'teleop_key = habitat_bridge.teleop_key:main',
        ],
    },
)
