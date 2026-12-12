"""
Modul Pencatatan Absensi Berbasis NIM (save_absensi.py)
Berdiri sendiri menggunakan koneksi database.py tanpa mengubah isi database.py.
Format id_absensi menggunakan NIM mahasiswa (contoh: A3202500011, panjang <= 11 karakter).
"""

import datetime
import database as db


def save_absensi(nim, id_jadwal=None, status_kehadiran="Hadir", tanggal=None, waktu_absen=None, cek_duplikasi=True):
    """
    Menyimpan catatan absensi ke tabel t_absensi dengan id_absensi berbasis NIM.
    Jika id_jadwal tidak diberikan, otomatis mengambil jadwal kuliah yang sedang aktif.
    """
    if not id_jadwal:
        jadwal = db.dapatkan_jadwal_aktif()
        if not jadwal:
            return {
                "status": "tidak_ada_jadwal",
                "pesan": "Tidak ada jadwal kuliah yang sedang aktif pada jam ini."
            }
        id_jadwal = jadwal["id_jadwal"]

    sekarang = datetime.datetime.now()
    tgl = tanggal or sekarang.date()
    wkt = waktu_absen or sekarang.time().replace(microsecond=0)
    clean_nim = str(nim).strip().upper()

    conn = db.get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                # 1. Validasi NIM ada di t_mahasiswa
                cur.execute("SELECT nama FROM t_mahasiswa WHERE nim = %s;", (clean_nim,))
                mhs = cur.fetchone()
                if not mhs:
                    raise ValueError(f"Mahasiswa dengan NIM {clean_nim} belum terdaftar di t_mahasiswa!")

                # 2. Validasi id_jadwal ada di t_jadwal
                cur.execute("SELECT 1 FROM t_jadwal WHERE id_jadwal = %s;", (id_jadwal,))
                if not cur.fetchone():
                    raise ValueError(f"Jadwal {id_jadwal} tidak terdaftar di tabel t_jadwal!")

                # 3. Cek duplikasi absensi pada jadwal & tanggal yang sama
                if cek_duplikasi:
                    cur.execute("""
                        SELECT id_absensi FROM t_absensi
                        WHERE nim = %s AND id_jadwal = %s AND tanggal = %s
                        LIMIT 1;
                    """, (clean_nim, id_jadwal, tgl))
                    existing = cur.fetchone()
                    if existing:
                        return {
                            "status": "sudah_absen",
                            "id_absensi": existing[0],
                            "nim": clean_nim,
                            "nama": mhs[0],
                            "pesan": f"{mhs[0]} ({clean_nim}) sudah tercatat hadir hari ini (ID: {existing[0]})."
                        }

                # 4. Bentuk id_absensi berbasis NIM (A3202500011, A3202500012, dst., muat di VARCHAR(11))
                cur.execute("SELECT COUNT(*) FROM t_absensi WHERE nim = %s;", (clean_nim,))
                urutan = cur.fetchone()[0] + 1
                kode_urutan = str(urutan) if urutan < 10 else chr(55 + min(urutan, 35))
                id_absensi = f"{clean_nim[:10]}{kode_urutan}"

                # 5. Simpan ke t_absensi
                cur.execute("""
                    INSERT INTO t_absensi (
                        id_absensi, nim, id_jadwal, tanggal, waktu_absen, status_kehadiran
                    ) VALUES (%s, %s, %s, %s, %s, %s);
                """, (
                    id_absensi,
                    clean_nim,
                    id_jadwal,
                    tgl,
                    wkt,
                    status_kehadiran
                ))

        return {
            "status": "berhasil",
            "id_absensi": id_absensi,
            "nim": clean_nim,
            "nama": mhs[0],
            "id_jadwal": id_jadwal,
            "tanggal": str(tgl),
            "waktu_absen": str(wkt),
            "status_kehadiran": status_kehadiran,
            "pesan": f"Absensi berhasil dicatat untuk {mhs[0]} dengan ID {id_absensi}."
        }
    finally:
        db.close_connection(conn)


# Alias kompatibilitas
catat_absensi = save_absensi
catat_absensi_nim = save_absensi


if __name__ == "__main__":
    # Pengujian langsung dari terminal
    hasil = save_absensi(nim="A320250001")
    print("[TEST SAVE_ABSENSI]", hasil)