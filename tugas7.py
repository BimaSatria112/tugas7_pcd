import cv2
import numpy as np
import matplotlib.pyplot as plt
import pywt
from skimage.metrics import peak_signal_noise_ratio as psnr

# =========================
# 1. LOAD & SAMAKAN UKURAN
# =========================
img = cv2.imread('natural.png', 0)
img_noise = cv2.imread('noise.png', 0)

# resize agar sama
h = min(img.shape[0], img_noise.shape[0])
w = min(img.shape[1], img_noise.shape[1])

img = cv2.resize(img, (w, h))
img_noise = cv2.resize(img_noise, (w, h))

# =========================
# 2. FFT
# =========================
def compute_fft(image):
    f = np.fft.fft2(image)
    fshift = np.fft.fftshift(f)
    magnitude = np.log(1 + np.abs(fshift))
    phase = np.angle(fshift)
    return fshift, magnitude, phase

def show_fft(image, title):
    fshift, mag, phase = compute_fft(image)
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1), plt.imshow(image, cmap='gray'), plt.title(title)
    plt.subplot(1,3,2), plt.imshow(mag, cmap='gray'), plt.title('Magnitude')
    plt.subplot(1,3,3), plt.imshow(phase, cmap='gray'), plt.title('Phase')
    plt.show()
    return fshift

# =========================
# 3. REKONSTRUKSI
# =========================
def reconstruct(fshift):
    magnitude = np.abs(fshift)
    phase = np.angle(fshift)

    img_mag = np.abs(np.fft.ifft2(np.fft.ifftshift(magnitude)))
    img_phase = np.abs(np.fft.ifft2(np.fft.ifftshift(np.exp(1j * phase))))

    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1), plt.imshow(img_mag, cmap='gray'), plt.title('Magnitude Only')
    plt.subplot(1,2,2), plt.imshow(img_phase, cmap='gray'), plt.title('Phase Only')
    plt.show()

# =========================
# 4. FREKUENSI DOMINAN
# =========================
def show_dominant_freq(fshift):
    magnitude = np.abs(fshift)
    threshold = np.max(magnitude) * 0.8
    peaks = np.where(magnitude > threshold)

    plt.imshow(np.log(1 + magnitude), cmap='gray')
    plt.scatter(peaks[1], peaks[0], color='red', s=10)
    plt.title("Dominant Frequencies")
    plt.show()

# =========================
# 5. FILTER
# =========================
def ideal_lowpass(shape, cutoff):
    rows, cols = shape
    mask = np.zeros((rows, cols))
    crow, ccol = rows//2, cols//2

    for i in range(rows):
        for j in range(cols):
            if (i-crow)**2 + (j-ccol)**2 <= cutoff**2:
                mask[i,j] = 1
    return mask

def gaussian_lowpass(shape, cutoff):
    rows, cols = shape
    crow, ccol = rows//2, cols//2
    x, y = np.meshgrid(np.arange(cols), np.arange(rows))
    return np.exp(-((x-ccol)**2 + (y-crow)**2) / (2*cutoff**2))

def highpass(mask):
    return 1 - mask

def bandpass(shape, low, high):
    return ideal_lowpass(shape, high) - ideal_lowpass(shape, low)

def notch_filter(shape, centers, radius=10):
    rows, cols = shape
    mask = np.ones((rows, cols))
    for cx, cy in centers:
        for i in range(rows):
            for j in range(cols):
                if (i-cx)**2 + (j-cy)**2 <= radius**2:
                    mask[i,j] = 0
    return mask

def apply_filter(fshift, mask):
    filtered = fshift * mask
    img_back = np.fft.ifft2(np.fft.ifftshift(filtered))
    return np.abs(img_back)

# =========================
# 6. FFT ANALISIS
# =========================
fshift_noise = show_fft(img_noise, "Noisy Image")
reconstruct(fshift_noise)
show_dominant_freq(fshift_noise)

# =========================
# 7. VARIASI CUTOFF
# =========================
cutoffs = [10, 30, 60]

plt.figure(figsize=(12,4))
for i, c in enumerate(cutoffs):
    mask = gaussian_lowpass(img_noise.shape, c)  # FIX SHAPE
    result = apply_filter(fshift_noise, mask)
    plt.subplot(1,3,i+1)
    plt.imshow(result, cmap='gray')
    plt.title(f'Gaussian LPF {c}')
plt.show()

# =========================
# 8. IDEAL vs GAUSSIAN
# =========================
mask_ideal = ideal_lowpass(img_noise.shape, 30)
mask_gauss = gaussian_lowpass(img_noise.shape, 30)

res_ideal = apply_filter(fshift_noise, mask_ideal)
res_gauss = apply_filter(fshift_noise, mask_gauss)

plt.figure(figsize=(10,4))
plt.subplot(1,2,1), plt.imshow(res_ideal, cmap='gray'), plt.title("Ideal LPF")
plt.subplot(1,2,2), plt.imshow(res_gauss, cmap='gray'), plt.title("Gaussian LPF")
plt.show()

# =========================
# 9. BANDPASS
# =========================
mask_band = bandpass(img_noise.shape, 10, 50)
res_band = apply_filter(fshift_noise, mask_band)

plt.imshow(res_band, cmap='gray')
plt.title("Bandpass Result")
plt.show()

# =========================
# 10. NOTCH FILTER
# =========================
rows, cols = img_noise.shape
centers = [(rows//2, cols//2 + 30), (rows//2, cols//2 - 30)]
mask_notch = notch_filter(img_noise.shape, centers, radius=5)

res_notch = apply_filter(fshift_noise, mask_notch)

plt.imshow(res_notch, cmap='gray')
plt.title("Notch Filter Result")
plt.show()

# =========================
# 11. SPATIAL vs FREQUENCY
# =========================
spatial = cv2.GaussianBlur(img_noise, (5,5), 0)

plt.figure(figsize=(10,4))
plt.subplot(1,2,1), plt.imshow(spatial, cmap='gray'), plt.title("Spatial")
plt.subplot(1,2,2), plt.imshow(res_gauss, cmap='gray'), plt.title("Frequency")
plt.show()

# =========================
# 12. WAVELET
# =========================
coeffs_haar = pywt.wavedec2(img_noise, 'haar', level=2)
coeffs_db4 = pywt.wavedec2(img_noise, 'db4', level=2)

def show_wavelet(coeffs, title):
    cA, (cH, cV, cD), _ = coeffs
    plt.figure(figsize=(8,8))
    plt.subplot(2,2,1), plt.imshow(cA, cmap='gray'), plt.title(title+" Approx")
    plt.subplot(2,2,2), plt.imshow(cH, cmap='gray'), plt.title("H")
    plt.subplot(2,2,3), plt.imshow(cV, cmap='gray'), plt.title("V")
    plt.subplot(2,2,4), plt.imshow(cD, cmap='gray'), plt.title("D")
    plt.show()

show_wavelet(coeffs_haar, "Haar")
show_wavelet(coeffs_db4, "DB4")

# =========================
# 13. REKONSTRUKSI WAVELET
# =========================
coeffs_filtered = list(coeffs_db4)
coeffs_filtered[1:] = [(None, None, None)] * (len(coeffs_db4)-1)

recon_wavelet = pywt.waverec2(coeffs_filtered, 'db4')

plt.imshow(recon_wavelet, cmap='gray')
plt.title("Wavelet Approx Only")
plt.show()

# =========================
# 14. EVALUASI (FIX DTYPE)
# =========================
img_u8 = img.astype(np.uint8)
spatial_u8 = np.clip(spatial, 0, 255).astype(np.uint8)
gauss_u8 = np.clip(res_gauss, 0, 255).astype(np.uint8)
notch_u8 = np.clip(res_notch, 0, 255).astype(np.uint8)

print("PSNR Spatial:", psnr(img_u8, spatial_u8, data_range=255))
print("PSNR Frequency:", psnr(img_u8, gauss_u8, data_range=255))
print("PSNR Notch:", psnr(img_u8, notch_u8, data_range=255))