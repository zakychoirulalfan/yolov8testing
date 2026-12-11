from pathlib import Path
import json
import cv2
from insightface.app import FaceAnalysis

# Impor modul database PostgreSQL resmi Anda (sesuaikan nama filenya jika berbeda)
import database as db

# Folder utama foto mahasiswa
FOLDER_DATA = Path("data_wajah")

# Data identitas mahasiswa (lengkapi tingkat & program_studi sesuai kolom t_mahasiswa)
MAHASISWA = {
    "A320250010": {
        "nama": "Gavra Darius Ulul Albab",
        "tingkat": "Semester 3",
        "program_studi": "Rekayasa Perangkat Lunak",
        "folder_foto": "A320250010",
    }
}


def inisialisasi_insightface():
    """Memuat model InsightFace untuk ekstraksi embedding 512 dimensi."""
    app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app


def simpan_mahasiswa_ke_postgres(nim, nama, tingkat, program_studi):
    """Menyimpan atau memperbarui master biodata mahasiswa di tabel t_mahasiswa."""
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

    # 1. Pastikan koneksi & ke-6 tabel PostgreSQL sudah siap
    ok, msg, _ = db.test_connection()
    if not ok:
        print(f"[ERROR KONEKSI] {msg}")
        return
    db.create_tables()

    # 2. Inisialisasi model InsightFace sekali di awal
    print("[INFO] Memuat model InsightFace...")
    face_app = inisialisasi_insightface()

    for nim, data in MAHASISWA.items():
        folder_foto = FOLDER_DATA / data["folder_foto"]

        if not folder_foto.exists():
            print(f"[PERINGATAN] Folder foto belum ada: {folder_foto}")
            continue

        file_foto = [
            p for p in folder_foto.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]

        if not file_foto:
            print(f"[PERINGATAN] Belum ada foto untuk {nim}")
            continue

        # 3. Simpan biodata mahasiswa ke t_mahasiswa terlebih dahulu (wajib sebelum FK t_datawajah)
        simpan_mahasiswa_ke_postgres(
            nim=nim,
            nama=data["nama"],
            tingkat=data.get("tingkat", "-"),
            program_studi=data.get("program_studi", "-"),
        )

        print(f"Mahasiswa: {data['nama']} ({nim})")
        jumlah_tersimpan = 0

        # 4. Ekstrak embedding tiap foto & simpan ke t_datawajah
        for path_img in file_foto:
            img_bgr = cv2.imread(str(path_img))
            if img_bgr is None:
                print(f"  [GAGAL BACA] {path_img.name}")
                continue

            faces = face_app.get(img_bgr)
            if len(faces) == 0:
                print(f"  [DILEWATI] Wajah tidak terdeteksi di {path_img.name}")
                continue

            # Ambil wajah terbesar jika lebih dari satu wajah tertangkap di foto
            wajah_utama = max(
                faces,
                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
            )
            embedding_512 = wajah_utama.normed_embedding
            foto_bytes = path_img.read_bytes()

            berhasil, id_dw, status = db.save_face_data(
                nim=nim,
                foto_bytes=foto_bytes,
                embedding_array=embedding_512,
                cek_duplikat_foto=True
            )

            if berhasil:
                jumlah_tersimpan += 1
                print(f"  [BARU] {path_img.name} -> ID: {id_dw}")
            else:
                print(f"  [DUPLIKAT] {path_img.name} sudah ada di DB (ID: {id_dw})")

        print(f"Total foto baru masuk PostgreSQL: {jumlah_tersimpan}/{len(file_foto)}")
        print("-" * 40)

    # 5. Tetap simpan salinan JSON lokal sebagai backup
    file_json = FOLDER_DATA / "mahasiswa.json"
    file_json.write_text(
        json.dumps(MAHASISWA, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Backup daftar mahasiswa tersimpan di: {file_json}")


if __name__ == "__main__":
    simpan_daftar_mahasiswa()