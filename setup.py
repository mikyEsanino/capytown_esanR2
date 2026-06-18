from glob import glob
from setuptools import find_packages, setup

package_name = 'capytown_esan'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Equipo CapyTown',
    maintainer_email='equipo@capytown.local',
    description='Paquete ROS2 para CapyTown RC-2 Lane Following',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
    'console_scripts': [
        'lane_controller = capytown_esan.lane_controller:main',
        'lane_detector = capytown_esan.lane_detector:main',
    ],
},
)