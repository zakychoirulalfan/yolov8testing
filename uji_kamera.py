import os
import sys
import time
import math
import cv2
import numpy as np
import onnxruntime as ort
import tkinter as tk
from tkinter import simpledialog
from ultralytics import YOLO
from insightface.app import FaceAnalysis
from threading import Thread

import config
import save_absensi as absensi_mod
from database import (
    get_face_data,
    dapatkan_jadwal_aktif,
    test_connection
)


class WebcamVideoStream:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False

    def start(self):
        Thread(target=self.update, args=(), daemon=True).start()
        return self

    def update(self):
        while True:
            if self.stopped:
                return
            (self.grabbed, self.frame) = self.stream.read()

    def read(self):
        return self.grabbed, self.frame

    def stop(self):
        self.stopped = True
        self.stream.release()


riwayat_absen_terakhir = {}
hitungan_frame_valid = {}
hitungan_frame_kembar = 0
cooldown_popup_kembar = 0
pesan_notifikasi_absen = ""
warna_notifikasi = (0, 180, 0)
waktu_tampil_notifikasi = 0

# Batas minimal selisih skor antara kandidat ke-1 dan ke-2
MARGIN_KEMBAR_MINIMAL = 0.08
SYARAT_FRAME_KEMBAR = 5


def minta_verifikasi_nim_kembar(kandidat_1, kandidat_2):
    """
    Membuka popup Tkinter bawaan Python untuk memasukkan 4 digit terakhir NIM
    saat sistem mendeteksi kemiripan wajah tinggi antara dua mahasiswa (kembar).
    """
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    pesan_dialog = (
        f"Kemiripan wajah tinggi terdeteksi antara dua mahasiswa:\n"
        f"1. {kandidat_1['nama']} (Skor: {kandidat_1['skor']:.2f})\n"
        f"2. {kandidat_2['nama']} (Skor: {kandidat_2['skor']:.2f})\n\n"
        f"Masukkan 4 DIGIT TERAKHIR NIM Anda untuk verifikasi:"
    )

    kode_input = simpledialog.askstring(
        "Verifikasi Identitas Kembar",
        pesan_dialog,
        parent=root
    )
    root.destroy()

    if not kode_input:
        return None

    kode_bersih = kode_input.strip().upper()
    if len(kode_bersih) < 4:
        return None

    # Cocokkan 4 digit terakhir NIM dengan salah satu dari dua kandidat
    for kandidat in (kandidat_1, kandidat_2):
        if kandidat["nim"].upper().endswith(kode_bersih[-4:]):
            return kandidat

    return None


def hitung_jarak_meter(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    a = math.sin(delta_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def cek_liveness_gabungan(session, frame_bgr, bbox):
    """
    Menggabungkan MiniFASNetV2 ONNX + Analisis Pantulan & Bingkai Layar HP.
    """
    h_img, w_img, _ = frame_bgr.shape
    x1, y1, x2, y2 = map(int, bbox)
    w_box, h_box = x2 - x1, y2 - y1

    pad_x, pad_y = int(w_box * 0.35), int(h_box * 0.35)
    fx1, fy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    fx2, fy2 = min(w_img, x2 + pad_x), min(h_img, y2 + pad_y)
    area_cek = frame_bgr[fy1:fy2, fx1:fx2]

    if area_cek.size == 0:
        return False, 0.0, "AREA KOSONG"