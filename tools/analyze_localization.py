#!/usr/bin/env python3
"""Shared camera-coordinate box geometry for pedestrian localization analyses."""
import numpy as np
import analyze_vehicle_results as analysis


def iou(pred, gt):
    return float(analysis.overlaps({'name':['Car'],'boxes':np.array([pred])},
                                   {'name':['Car'],'boxes':np.array([gt])})[0,0])


def center(box):
    return np.array([box[3],box[4]-box[0]/2,box[5]])


def substitute(pred, gt, component):
    result = pred.copy()
    c = center(pred)
    if component == 'center':
        c = center(gt)
    elif component == 'size':
        result[:3] = gt[:3]
    elif component == 'yaw':
        result[6] = gt[6]
    else:
        raise ValueError(component)
    result[3:6] = c + np.array([0,result[0]/2,0])
    return result


def point_count(rect, box):
    delta = rect - box[3:6]
    c,s = np.cos(box[6]),np.sin(box[6])
    x = delta[:,0]*c-delta[:,2]*s
    z = delta[:,0]*s+delta[:,2]*c
    return int(((np.abs(x)<=box[2]/2) & (np.abs(z)<=box[1]/2) &
                (delta[:,1]<=0) & (delta[:,1]>=-box[0])).sum())
