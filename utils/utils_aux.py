from datetime import datetime
import numpy as np
import scipy.stats
import sys

def timer(start_time=None):
	''' Function to track elapsed time print time'''
	if not start_time:
		start_time = datetime.now()
		return start_time
	elif start_time:
		thour, temp_sec = divmod((datetime.now() - start_time).total_seconds(), 3600)
		tmin, tsec = divmod(temp_sec, 60)

		return '%ih %imin and %ss.' % (thour, tmin, round(tsec, 2))


def mean_confidence_interval(data, confidence=0.95):
    a = 1.0 * np.array(data)
    n = len(a)
    m, se = np.mean(a), scipy.stats.sem(a)
    h = se * scipy.stats.t.ppf((1 + confidence) / 2., n-1)
    return m, m-h, m+h


def confidence_interval(data, confidence=0.95):
    a = 1.0 * np.array(data)
    n = len(a)
    m, se = np.mean(a), scipy.stats.sem(a)
    h = se * scipy.stats.t.ppf((1 + confidence) / 2., n-1)
    return h
    