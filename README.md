# MPM for Snow Simulation

![mpm](https://github.com/user-attachments/assets/97caaa71-ebaa-4028-8ffc-8c1d9da73e75)

## Overview
This is a reimplementation of A Material Point Method For Snow Simulation (https://disneyanimation.com/publications/a-material-point-method-for-snow-simulation/) in 2D using Python and Taichi Lang. The simulation is of two snow squares falling from the sky. They collide with each other and land on the floor. The snow is soft and its properties can be changed in main.py.

## Contents
- main.py: run script to run MPM simulation
- wall.py: source code for floor and walls in simulation
- environment.yml: copy of Conda environment used to run main.py for reference

## Installation Instructions
- Python 3.10.16
- pip install taichi

## Instructions
After installation, run main.py via `python main.py`. This will generate the simulation that can be watched in real time. wall.py must be in the same directory for the imports to work when running main.py.

Code was tested using Windows 11, Python 3.10.16, and Taichi 1.7.2.
