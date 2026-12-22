import cv2
import numpy as np
import pandas as pd
import streamlit as st
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity

st.set_page_config(page_title="LPBlur Enhancement", layout="wide")


def applyEnhancements(grayImg):
    equalized = cv2.equalizeHist(grayImg)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(grayImg)
    gamma = np.clip(255 * ((grayImg / 255.0) ** (1 / 1.5)), 0, 255).astype(np.uint8)
    gaussian = cv2.GaussianBlur(grayImg, (5, 5), 1.0)
    unsharp = cv2.addWeighted(grayImg, 1.5, gaussian, -0.5, 0)

    return {
        "Original": grayImg,
        "Histogram Equalization": equalized,
        "CLAHE": clahe,
        "Gamma Correction": gamma,
        "Unsharp Masking": unsharp,
    }


def readGray(uploadedFile):
    data = np.frombuffer(uploadedFile.getvalue(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


st.title("License Plate Enhancement")

uploadCol1, uploadCol2, methodCol = st.columns([2, 2, 1.5])
blurFile = uploadCol1.file_uploader("Blurred image", type=["png", "jpg", "jpeg"])
sharpFile = uploadCol2.file_uploader("Sharp reference (optional)", type=["png", "jpg", "jpeg"])

enhancementNames = [
    "Histogram Equalization",
    "CLAHE",
    "Gamma Correction",
    "Unsharp Masking",
]
selectedMethod = methodCol.selectbox("Enhancement method", enhancementNames)

if blurFile:
    blurGray = readGray(blurFile)
    sharpGray = readGray(sharpFile) if sharpFile else None
    allImages = applyEnhancements(blurGray)
    enhancedImg = allImages[selectedMethod]

    imgCols = st.columns(3 if sharpGray is not None else 2)
    imgCols[0].image(blurGray, caption="Blurred", use_container_width=True)
    imgCols[1].image(enhancedImg, caption=selectedMethod, use_container_width=True)
    if sharpGray is not None:
        imgCols[2].image(sharpGray, caption="Sharp reference", use_container_width=True)

    if sharpGray is not None:
        if sharpGray.shape == enhancedImg.shape:
            m1, m2, m3 = st.columns(3)
            m1.metric("MSE", f"{mean_squared_error(sharpGray, enhancedImg):.2f}")
            m2.metric("PSNR", f"{peak_signal_noise_ratio(sharpGray, enhancedImg, data_range=255):.2f}")
            m3.metric("SSIM", f"{structural_similarity(sharpGray, enhancedImg, data_range=255):.4f}")

            metricRows = []
            for name, img in allImages.items():
                if name == "Original":
                    continue
                metricRows.append({
                    "Method": name,
                    "MSE": round(float(mean_squared_error(sharpGray, img)), 2),
                    "PSNR": round(float(peak_signal_noise_ratio(sharpGray, img, data_range=255)), 2),
                    "SSIM": round(float(structural_similarity(sharpGray, img, data_range=255)), 4),
                })
            st.dataframe(pd.DataFrame(metricRows), use_container_width=True, hide_index=True)
        else:
            st.warning("Both images must have the same size")

    pngBytes = cv2.imencode(".png", enhancedImg)[1].tobytes()
    st.download_button("Download enhanced image", pngBytes, "enhanced.png", "image/png")
