import os
import sys
import time
import math
import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO
from insightface.app import FaceAnalysis
from threading import Thread

import config
from database import (
    get_connection,
    close_connection,
    get_face_data,
    save_absensi,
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
pesan_notifikasi_absen = ""
warna_notifikasi = (0, 180, 0)
waktu_tampil_notifikasi = 0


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

    # 1. Cek tekstur & pantulan cahaya layar (Moiré & Glare) pada area wajah + sekitarnya
    pad_x, pad_y = int(w_box * 0.35), int(h_box * 0.35)
    fx1, fy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    fx2, fy2 = min(w_img, x2 + pad_x), min(h_img, y2 + pad_y)
    area_cek = frame_bgr[fy1:fy2, fx1:fx2]

    if area_cek.size == 0:
        return False, 0.0, "AREA KOSONG"

    gray = cv2.cvtColor(area_cek, cv2.COLOR_BGR2GRAY)
    # Layar HP memiliki cahaya backlight terang (piksel jenuh > 240)
    rasio_backlight = float(np.mean(gray > 240))
    # Layar HP yang direkam kamera mengalami penurunan variasi frekuensi tinggi lokal (moiré/blur)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if rasio_backlight > 0.05:
        return False, rasio_backlight, "SPOOF: PANTULAN LAYAR HP"

    if laplacian_var < 35.0:
        return False, laplacian_var, "SPOOF: TEKSTUR FOTO/LAYAR"

    # 2. Evaluasi model ONNX (MiniFASNetV2)
    if session is not None:
        scale = 2.7
        cx, cy = x1 + w_box / 2, y1 + h_box / 2
        new_w, new_h = w_box * scale, h_box * scale
        nx1 = max(0, int(cx - new_w / 2))
        ny1 = max(0, int(cy - new_h / 2))
        nx2 = min(w_img, int(cx + new_w / 2))
        ny2 = min(h_img, int(cy + new_h / 2))

        crop = frame_bgr[ny1:ny2, nx1:nx2]
        if crop.size > 0:
            input_meta = session.get_inputs()[0]
            input_name = input_meta.name
            target_h = input_meta.shape[2] if isinstance(input_meta.shape[2], int) else 80
            target_w = input_meta.shape[3] if isinstance(input_meta.shape[3], int) else 80

            img_resized = cv2.resize(crop, (target_w, target_h))
            img_input = img_resized.transpose(2, 0, 1).astype(np.float32)
            img_input = np.expand_dims(img_input, axis=0)

            logits = session.run(None, {input_name: img_input})[0][0]
            exp_logits = np.exp(logits - np.max(logits))
            probs = exp_logits / np.sum(exp_logits)

            # Pada bobot yakhyo/MiniFASNetV2.onnx: index 0 = Real, index 1 = Spoof
            # (atau jika 3 kelas: index 1 = Real). Kita cek probabilitas terketat:
            if len(probs) == 2:
                skor_real = float(probs[0])
            else:
                skor_real = float(probs[1])

            if skor_real < 0.75:
                return False, skor_real, f"SPOOF ONNX ({skor_real:.2f})"
            return True, skor_real, "REAL"

    return True, 1.0, "REAL"


def main():
    global pesan_notifikasi_absen, warna_notifikasi, waktu_tampil_notifikasi

    print("=" * 68)
    print(" SISTEM ABSENSI WAJAH (ANTI-SPOOFING + DETEKSI PONSEL YOLO)")
    print("=" * 68)

    terhubung, pesan_db, _ = test_connection()
    if not terhubung:
        print(f"[ERROR] Database tidak terhubung: {pesan_db}")
        return

    referensi = get_face_data()
    print(f" [+] {len(referensi)} identitas wajah dimuat.")

    jadwal_aktif = dapatkan_jadwal_aktif()
    id_jadwal_aktif = jadwal_aktif["id_jadwal"] if jadwal_aktif else None
    print(f" [+] Jadwal Aktif: {id_jadwal_aktif if id_jadwal_aktif else 'Tidak Ada'}")

    app = FaceAnalysis(
        name="buffalo_l",
        root=str(config.MODELS_CACHE_DIR),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    app.prepare(ctx_id=0, det_size=(config.DETECTION_SIZE, config.DETECTION_SIZE))

    spoof_ai = None
    if config.MODEL_ANTISPOOF.exists():
        spoof_ai = ort.InferenceSession(str(config.MODEL_ANTISPOOF), providers=["CPUExecutionProvider"])
        print(f" [+] Anti-Spoofing ONNX aktif: {config.MODEL_ANTISPOOF}")

    # Detektor HP (class 67 = cell phone) dengan threshold rendah (0.25) agar HP miring/dekat tetap tertangkap
    yolo_hp = YOLO("yolo11n.pt")

    jarak_mahasiswa = hitung_jarak_meter(
        config.GPS_MOCK_LAT, config.GPS_MOCK_LON,
        config.KELAS_LAT, config.KELAS_LON
    )

    kamera = WebcamVideoStream(src=0).start()
    cv2.namedWindow("Sistem Absensi Mahasiswa - YOLO & PostgreSQL", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Sistem Absensi Mahasiswa - YOLO & PostgreSQL", 960, 680)
    prev_time = time.time()
    SYARAT_FRAME_VALID = 4

    while True:
        berhasil, frame = kamera.read()
        if not berhasil or frame is None:
            continue

        frame = cv2.flip(frame, 1)
        waktu_sekarang = time.time()

        if jarak_mahasiswa > config.BATAS_RADIUS_METER:
            cv2.putText(frame, f"DITOLAK! Jarak: {jarak_mahasiswa:.1f}m", (20, frame.shape[0] // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            # 1. Deteksi Ponsel (cell phone = class 67)
            hasil_hp = yolo_hp.predict(frame, classes=[67], conf=0.25, verbose=False)
            hp_terdeteksi = False
            for r in hasil_hp:
                for box in r.boxes:
                    hp_terdeteksi = True
                    hx1, hy1, hx2, hy2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (0, 0, 255), 3)
                    cv2.putText(frame, "DILARANG MEMBAWA HP!", (hx1, max(25, hy1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            wajah_terdeteksi = app.get(frame)

            if len(wajah_terdeteksi) > 0:
                wajah_utama = max(wajah_terdeteksi, key=lambda w: (w.bbox[2] - w.bbox[0]) * (w.bbox[3] - w.bbox[1]))
                x1, y1, x2, y2 = map(int, wajah_utama.bbox)

                if hp_terdeteksi:
                    is_asli = False
                    skor_live = 0.0
                    alasan = "SPOOF: OBJEK HP TERDETEKSI"
                else:
                    is_asli, skor_live, alasan = cek_liveness_gabungan(spoof_ai, frame, wajah_utama.bbox)

                if not is_asli:
                    hitungan_frame_valid.clear()
                    warna = (0, 0, 255)
                    teks_label = alasan
                else:
                    embedding_kamera = wajah_utama.normed_embedding
                    skor_identitas = {}

                    for ref in referensi:
                        skor = float(np.dot(embedding_kamera, ref["embedding"]))
                        nim_ref = ref["nim"]
                        if nim_ref not in skor_identitas or skor > skor_identitas[nim_ref]["skor"]:
                            skor_identitas[nim_ref] = {
                                "nim": nim_ref,
                                "nama": ref["nama"],
                                "prodi": ref["prodi"],
                                "skor": skor
                            }

                    urutan = sorted(skor_identitas.items(), key=lambda item: item[1]["skor"], reverse=True)

                    if urutan and urutan[0][1]["skor"] >= config.SIMILARITY_THRESHOLD:
                        nim_terpilih, terbaik = urutan[0]
                        skor_tertinggi = terbaik["skor"]
                        hitungan_frame_valid[nim_terpilih] = hitungan_frame_valid.get(nim_terpilih, 0) + 1
                        warna = (0, 255, 0)
                        teks_label = f"{terbaik['nama']} | {nim_terpilih} | Sim: {skor_tertinggi:.2f} | Live: {skor_live:.2f}"

                        if hitungan_frame_valid[nim_terpilih] >= SYARAT_FRAME_VALID:
                            terakhir_absen = riwayat_absen_terakhir.get(nim_terpilih, 0)
                            if (waktu_sekarang - terakhir_absen) > config.COOLDOWN_ABSEN_DETIK:
                                riwayat_absen_terakhir[nim_terpilih] = waktu_sekarang
                                if id_jadwal_aktif:
                                    try:
                                        hasil_absen = save_absensi(
                                            nim=nim_terpilih,
                                            id_jadwal=id_jadwal_aktif,
                                            status_kehadiran="Hadir",
                                            cek_duplikasi=True
                                        )
                                        if hasil_absen["status"] == "berhasil":
                                            pesan_notifikasi_absen = f"[HADIR] {terbaik['nama']} | ID: {hasil_absen['id_absensi']}"
                                            warna_notifikasi = (0, 180, 0)
                                        else:
                                            pesan_notifikasi_absen = f"[INFO] {terbaik['nama']} sudah absen hari ini."
                                            warna_notifikasi = (0, 165, 255)
                                        waktu_tampil_notifikasi = waktu_sekarang + 4.0
                                    except Exception as err:
                                        pesan_notifikasi_absen = f"[ERROR] {err}"
                                        warna_notifikasi = (0, 0, 255)
                                        waktu_tampil_notifikasi = waktu_sekarang + 4.0
                                else:
                                    pesan_notifikasi_absen = f"[PERINGATAN] {terbaik['nama']} - Jadwal Kosong."
                                    warna_notifikasi = (0, 140, 255)
                                    waktu_tampil_notifikasi = waktu_sekarang + 4.0
                    else:
                        hitungan_frame_valid.clear()
                        warna = (0, 0, 255)
                        skor_max = urutan[0][1]["skor"] if urutan else 0.0
                        teks_label = f"MAHASISWA TIDAK DIKENAL ({skor_max:.2f})"

                cv2.rectangle(frame, (x1, y1), (x2, y2), warna, 2)
                cv2.putText(frame, teks_label, (x1, max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.60, warna, 2)
            else:
                hitungan_frame_valid.clear()

        if waktu_sekarang < waktu_tampil_notifikasi and pesan_notifikasi_absen:
            cv2.rectangle(frame, (10, frame.shape[0] - 50), (frame.shape[1] - 10, frame.shape[0] - 10), warna_notifikasi, -1)
            cv2.putText(frame, pesan_notifikasi_absen, (20, frame.shape[0] - 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        jadwal_str = f"Jadwal: {id_jadwal_aktif}" if id_jadwal_aktif else "Jadwal: Tidak Ada"
        teks_info = f"FPS: {fps:.1f} | {jadwal_str} | ANTI-SPOOF V2 AKTIF"
        cv2.putText(frame, teks_info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        cv2.imshow("Sistem Absensi Mahasiswa - YOLO & PostgreSQL", frame)
        if (cv2.waitKey(1) & 0xFF == ord('q')) or (cv2.getWindowProperty("Sistem Absensi Mahasiswa - YOLO & PostgreSQL", cv2.WND_PROP_VISIBLE) < 1):
            break

    kamera.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()