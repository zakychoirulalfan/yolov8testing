import csv
from pathlib import Path
import json
import cv2
from insightface.app import FaceAnalysis

import config
import database as db

# Folder utama foto mahasiswa
FOLDER_DATA = Path("data_wajah")

# Ambang batas kualitas foto wajah sebelum disimpan ke database
MIN_UKURAN_WAJAH_PX = 140       # Lebar & tinggi wajah minimal 140x140 piksel
MIN_LAPLACIAN_SHARPNESS = 65.0  # Skor ketajaman minimal (di bawah 65 dianggap blur)
MIN_DET_SCORE = 0.65            # Confidence minimal deteksi wajah

# Data identitas mahasiswa (otomatis dilengkapi dari mahasiswa.csv jika file tersedia)
MAHASISWA = {
    "A320250001": {
        "nama": "Zaky Choirul Alfan",
        "tingkat": "Semester 3",
        "program_studi": "Rekayasa Perangkat Lunak",
        "folder_foto": "A320250001",
    },
    "A320250010": {
        "nama": "Gavra Darius Ulul Albab",
        "tingkat": "Semester 3",
        "program_studi": "Rekayasa Perangkat Lunak",
        "folder_foto": "A320250010",
    },
    "A320250026": {
        "nama": "Bunga Safitri Puristiana Juniar",
        "tingkat": "Semester 3",
        "program_studi": "Rekayasa Perangkat Lunak",
        "folder_foto": "A320250026",
    },
    "A320250034": {
        "nama": "Januar Arif Wicaksono",
        "tingkat": "Semester 3",
        "program_studi": "Rekayasa Perangkat Lunak",
        "folder_foto": "A320250034",
    }
}


def muat_daftar_mahasiswa():
    """Menggabungkan dictionary MAHASISWA dengan mahasiswa.csv jika ada."""
    daftar = dict(MAHASISWA)
    csv_path = Path("mahasiswa.csv")
    if csv_path.exists():
        with open(csv_path, mode="r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                nim = (row.get("nim") or row.get("NIM") or "").strip()
                if nim:
                    daftar[nim] = {
                        "nama": (row.get("nama") or daftar.get(nim, {}).get("nama", nim)).strip(),
                        "tingkat": (row.get("tingkat") or "Semester 3").strip(),
                        "program_studi": (row.get("program_studi") or row.get("prodi") or "Rekayasa Perangkat Lunak").strip(),
                        "folder_foto": nim,
                    }
    return daftar


def inisialisasi_insightface():
    """Memuat model InsightFace untuk ekstraksi embedding 512 dimensi."""
    app = FaceAnalysis(
        name="buffalo_l",
        root=str(config.MODELS_CACHE_DIR),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    app.prepare(ctx_id=0, det_size=(config.DETECTION_SIZE, config.DETECTION_SIZE))
    return app


def cek_kualitas_wajah(img_bgr, face):
    """
    Memfilter ukuran minimal wajah dan ketajaman Laplacian pada area wajah.
    Mengembalikan tuple: (lolos_bool, lebar, tinggi, sharpness, pesan)
    """
    h_img, w_img, _ = img_bgr.shape
    x1, y1, x2, y2 = map(int, face.bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)

    lebar = x2 - x1
    tinggi = y2 - y1

    if lebar < MIN_UKURAN_WAJAH_PX or tinggi < MIN_UKURAN_WAJAH_PX:
        return (
            False,
            lebar,
            tinggi,
            0.0,
            f"Ukuran wajah terlalu kecil ({lebar}x{tinggi}px < {MIN_UKURAN_WAJAH_PX}px)"
        )

    crop_wajah = img_bgr[y1:y2, x1:x2]
    if crop_wajah.size == 0:
        return False, lebar, tinggi, 0.0, "Area wajah kosong"

    gray = cv2.cvtColor(crop_wajah, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if sharpness < MIN_LAPLACIAN_SHARPNESS:
        return (
            False,
            lebar,
            tinggi,
            sharpness,
            f"Foto buram/blur (Sharpness: {sharpness:.1f} < {MIN_LAPLACIAN_SHARPNESS})"
        )

    return True, lebar, tinggi, sharpness, "OK"


def simpan_mahasiswa_ke_postgres(nim, nama, tingkat, program_studi):
    """
    Menyimpan atau memperbarui biodata mahasiswa di t_mahasiswa (skema 5 tabel)
    tanpa menghapus kolom referensi_foto & face_embedding yang sudah ada.
    """
    conn = db.get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO t_mahasiswa (nim, nama, tingkat, program_studi)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (nim) DO UPDATE SET
                        nama = EXCLUDED.nama,
                        tingkat = EXCLUDED.tingkat,
                        program_studi = EXCLUDED.program_studi;
                """, (nim, nama, tingkat, program_studi))
    finally:
        db.close_connection(conn)


def simpan_daftar_mahasiswa():
    FOLDER_DATA.mkdir(parents=True, exist_ok=True)

    # 1. Pastikan koneksi & ke-5 tabel PostgreSQL sudah siap
    ok, msg, _ = db.test_connection()
    if not ok:
        print(f"[ERROR KONEKSI] {msg}")
        return
    db.create_tables()

    daftar_mhs = muat_daftar_mahasiswa()

    # 2. Inisialisasi model InsightFace sekali di awal
    print("[INFO] Memuat model InsightFace (buffalo_l)...")
    face_app = inisialisasi_insightface()

    for nim, data in daftar_mhs.items():
        # Mendukung nama folder 'A320250001' maupun 'A320250001 - Nama'
        folder_foto = FOLDER_DATA / data["folder_foto"]
        if not folder_foto.exists():
            kandidat_folder = [p for p in FOLDER_DATA.iterdir() if p.is_dir() and p.name.startswith(nim)]
            if kandidat_folder:
                folder_foto = kandidat_folder[0]
            else:
                print(f"[PERINGATAN] Folder foto belum ada untuk {nim}")
                continue

        file_foto = sorted([
            p for p in folder_foto.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ])

        if not file_foto:
            print(f"[PERINGATAN] Belum ada foto untuk {nim}")
            continue

        # 3. Simpan biodata mahasiswa ke t_mahasiswa
        simpan_mahasiswa_ke_postgres(
            nim=nim,
            nama=data["nama"],
            tingkat=data.get("tingkat", "Semester 3"),
            program_studi=data.get("program_studi", "Rekayasa Perangkat Lunak"),
        )

        print(f"Mahasiswa: {data['nama']} ({nim})")
        kandidat_terbaik = None

        # 4. Evaluasi semua foto di folder dengan filter ukuran & ketajaman Laplacian
        for path_img in file_foto:
            img_bgr = cv2.imread(str(path_img))
            if img_bgr is None:
                print(f"  [GAGAL BACA] {path_img.name}")
                continue

            faces = face_app.get(img_bgr)
            if len(faces) == 0:
                print(f"  [DILEWATI] Wajah tidak terdeteksi di {path_img.name}")
                continue

            wajah_utama = max(
                faces,
                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
            )
            skor_deteksi = float(wajah_utama.det_score)

            if skor_deteksi < MIN_DET_SCORE:
                print(f"  [DITOLAK] {path_img.name} -> det_score rendah ({skor_deteksi:.3f} < {MIN_DET_SCORE})")
                continue

            lolos, lebar, tinggi, sharpness, alasan = cek_kualitas_wajah(img_bgr, wajah_utama)
            if not lolos:
                print(f"  [DITOLAK] {path_img.name} -> {alasan}")
                continue

            skor_kualitas = (skor_deteksi * 100.0) + min(sharpness, 300.0) * 0.25
            print(
                f"  [LOLOS FILTER] {path_img.name} | {lebar}x{tinggi}px | "
                f"Sharpness: {sharpness:.1f} | det_score: {skor_deteksi:.3f}"
            )

            if kandidat_terbaik is None or skor_kualitas > kandidat_terbaik["skor"]:
                kandidat_terbaik = {
                    "skor": skor_kualitas,
                    "sharpness": sharpness,
                    "path": path_img,
                    "foto_bytes": path_img.read_bytes(),
                    "embedding": wajah_utama.normed_embedding
                }

        # 5. Simpan foto & embedding terbaik langsung ke baris t_mahasiswa
        if kandidat_terbaik:
            berhasil, id_res, status = db.save_face_data(
                nim=nim,
                foto_bytes=kandidat_terbaik["foto_bytes"],
                embedding_array=kandidat_terbaik["embedding"],
                cek_duplikat_foto=False
            )
            if berhasil:
                print(
                    f"  -> [TERSIMPAN KE t_mahasiswa] Foto terbaik: {kandidat_terbaik['path'].name} "
                    f"(Sharpness: {kandidat_terbaik['sharpness']:.1f})"
                )
            else:
                print(f"  -> [SUDAH TERUPDATE] Foto terbaik ({kandidat_terbaik['path'].name}) sudah ada di DB.")
        else:
            print(f"  -> [GAGAL] Tidak ada foto wajah tajam (>=140px) yang lolos filter untuk {nim}.")

        print("-" * 50)

    # 6. Simpan salinan JSON lokal sebagai backup
    file_json = FOLDER_DATA / "mahasiswa.json"
    file_json.write_text(
        json.dumps(daftar_mhs, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Backup daftar mahasiswa tersimpan di: {file_json}")


if __name__ == "__main__":
    simpan_daftar_mahasiswa()