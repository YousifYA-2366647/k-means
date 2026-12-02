#!/bin/bash

nvcc -O3 -std=c++14 -o kmeans_trial main_startcode.cu rng.cpp
