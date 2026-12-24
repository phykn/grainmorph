import cv2
import numpy as np


def smooth_boundary(points, alpha_ratio, beta_ratio):
    num = len(points)
    perimeter = cv2.arcLength(points.astype(np.float32).reshape(-1, 1, 2), closed=True)
    alpha, beta = float(alpha_ratio * perimeter), float(beta_ratio * perimeter)
    # On symmetric shapes the last bit decides ties, so the order of adding matters.
    coefs = (alpha * 2 + beta * 6 + 1, -(alpha + beta * 4), beta)
    kernel = np.zeros(num)
    # On a very short boundary lags coincide, and the nearest one prevails.
    for lag in reversed(range(min(3, num))):
        kernel[lag] = kernel[-lag] = coefs[lag]

    # The system is circulant, so it is solved in Fourier space; modes with a
    # near-zero eigenvalue are dropped, as a least-squares solve would drop them.
    eigenvalues = np.fft.fft(kernel)
    transformed = np.fft.fft(points, axis=0)
    magnitude = np.abs(eigenvalues)
    usable = magnitude > np.finfo(float).eps * num * magnitude.max()
    solution = np.zeros_like(transformed)
    np.divide(transformed, eigenvalues[:, None], out=solution, where=usable[:, None])
    return np.ascontiguousarray(np.fft.ifft(solution, axis=0).real)
