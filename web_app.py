import uuid
import datetime
from flask import Flask, render_template, request, redirect, url_for, jsonify
from psycopg2.extras import RealDictCursor

import database as db
import save_absensi as absensi_mod

app = Flask(__name__)

# Akun cadangan bawaan agar login demo tetap berjalan meskipun t_users belum diisi lengkap
FALLBACK_USERS = {
    '3434344': {'password': 'itesasemarang', 'role': 'admin', 'nama': 'Admin ITESA'},
    '202520262027': {'password': 'itesahebat', 'role': 'dosen', 'nama': 'Alya, S.Kom'},
}


def query_all(sql, params=None):
    """Helper membaca banyak baris dari PostgreSQL dalam bentuk list of dict."""
    conn = db.get_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, params or ())
            return cur.fetchall()
    finally:
        db.close_connection(conn)


def query_one(sql, params=None):
    """Helper membaca satu baris dari PostgreSQL dalam bentuk dict."""
    conn = db.get_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, params or ())
            return cur.fetchone()
    finally:
        db.close_connection(conn)


@app.route('/')
def index():
    return redirect(url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
@app.route('/admin/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        nidn = request.form.get('nidn', '').strip()
        password = request.form.get('password', '').strip()

        # 1. Cek ke tabel t_users di PostgreSQL terlebih dahulu
        user_db = query_one(
            "SELECT id_users, nama, password, role FROM t_users WHERE id_users = %s;",
            (nidn,)
        )
        if user_db and user_db['password'] == password:
            role = (user_db['role'] or '').lower()
            if role == 'admin':
                return redirect(url_for('admin_beranda'))
            return redirect(url_for('dosen_beranda'))

        # 2. Fallback ke akun bawaan
        user = FALLBACK_USERS.get(nidn)
        if user and user['password'] == password:
            if user['role'] == 'admin':
                return redirect(url_for('admin_beranda'))
            elif user['role'] == 'dosen':
                return redirect(url_for('dosen_beranda'))
        else:
            error = 'NIDN / ID atau Kata Sandi salah!'

    return render_template('admin/login.html', error=error)


@app.route('/admin/lupa-password', methods=['GET', 'POST'])
def lupa_password():
    error = None
    success = None
    if request.method == 'POST':
        email = request.form.get('email', '').strip()
        if not email:
            error = 'Silakan masukkan alamat email Anda.'
        else:
            user_email = query_one("SELECT id_users FROM t_users WHERE LOWER(email) = LOWER(%s);", (email,))
            if user_email:
                success = f'Instruksi reset kata sandi telah dikirim ke {email}. Silakan periksa kotak masuk Anda.'
            else:
                error = f'Email {email} tidak terdaftar di sistem.'
    return render_template('admin/lupa_password.html', error=error, success=success)


@app.route('/login/google')
def login_google():
    return redirect(url_for('login'))


@app.route('/admin/beranda')
def admin_beranda():
    hari_map = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']
    hari_ini = hari_map[datetime.datetime.now().weekday()]

    tot_mhs = query_one("SELECT COUNT(*) AS total FROM t_mahasiswa;")['total']
    tot_dsn = query_one("SELECT COUNT(*) AS total FROM t_users WHERE LOWER(role) = 'dosen';")['total']
    tot_jdw = query_one("SELECT COUNT(*) AS total FROM t_jadwal WHERE LOWER(hari) = LOWER(%s);", (hari_ini,))['total']
    tot_adu = query_one("SELECT COUNT(*) AS total FROM t_pengaduan;")['total']

    stats = {
        'total_mahasiswa': tot_mhs,
        'total_dosen': tot_dsn,
        'jadwal_hari_ini': tot_jdw,
        'laporan_kendala': tot_adu,
    }

    rows_kendala = query_all("""
        SELECT p.id_pengaduan AS id, COALESCE(m.nama, p.nim) AS nama, p.nim,
               COALESCE(m.program_studi, '-') AS prodi,
               COALESCE(p.status_pengaduan, 'Kendala') AS status
        FROM t_pengaduan p
        LEFT JOIN t_mahasiswa m ON p.nim = m.nim
        ORDER BY p.id_pengaduan DESC LIMIT 5;
    """)

    rows_absensi = query_all("""
        SELECT COALESCE(m.nama, a.nim) AS nama,
               COALESCE(m.program_studi, '-') AS prodi,
               TO_CHAR(a.tanggal, 'DD-MM-YYYY') AS tanggal,
               COALESCE(j.ruang_kelas, '-') AS ruang,
               TO_CHAR(a.waktu_absen, 'HH24:MI') AS waktu
        FROM t_absensi a
        LEFT JOIN t_mahasiswa m ON a.nim = m.nim
        LEFT JOIN t_jadwal j ON a.id_jadwal = j.id_jadwal
        ORDER BY a.tanggal DESC, a.waktu_absen DESC LIMIT 5;
    """)

    return render_template(
        'admin/beranda.html',
        active_page='beranda',
        stats=stats,
        laporan_kendala=rows_kendala,
        absensi_terbaru=rows_absensi
    )


@app.route('/admin/mahasiswa')
def admin_mahasiswa():
    rows = query_all("""
        SELECT nim, nama, tingkat, program_studi AS prodi,
               CASE WHEN face_embedding IS NOT NULL THEN 'Aman' ELSE 'Belum Foto' END AS status
        FROM t_mahasiswa
        ORDER BY nim ASC;
    """)
    return render_template(
        'admin/mahasiswa_list.html',
        active_page='mahasiswa',
        daftar_mahasiswa=rows
    )


@app.route('/admin/mahasiswa/tambah', methods=['GET', 'POST'])
def admin_mahasiswa_tambah():
    if request.method == 'POST':
        nim = request.form.get('nim', '').strip().upper()
        nama = request.form.get('nama', '').strip()
        tingkat = request.form.get('tingkat', 'Semester 3').strip()
        prodi = request.form.get('prodi', 'Rekayasa Perangkat Lunak').strip()

        if nim and nama:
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
                        """, (nim, nama, tingkat, prodi))
            finally:
                db.close_connection(conn)
        return redirect(url_for('admin_mahasiswa'))
    return render_template('admin/mahasiswa_form.html', active_page='mahasiswa', mode='tambah', mhs=None)


@app.route('/admin/mahasiswa/edit/<nim>', methods=['GET', 'POST'])
def admin_mahasiswa_edit(nim):
    mhs = query_one("SELECT nim, nama, tingkat, program_studi AS prodi FROM t_mahasiswa WHERE nim = %s;", (nim,))
    if request.method == 'POST':
        nama = request.form.get('nama', '').strip()
        tingkat = request.form.get('tingkat', '').strip()
        prodi = request.form.get('prodi', '').strip()
        conn = db.get_connection()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        UPDATE t_mahasiswa
                        SET nama = %s, tingkat = %s, program_studi = %s
                        WHERE nim = %s;
                    """, (nama, tingkat, prodi, nim))
        finally:
            db.close_connection(conn)
        return redirect(url_for('admin_mahasiswa'))
    return render_template('admin/mahasiswa_form.html', active_page='mahasiswa', mode='edit', mhs=mhs)


@app.route('/admin/dosen')
def admin_dosen():
    rows = query_all("""
        SELECT id_users AS nidn, nama, email
        FROM t_users
        WHERE LOWER(role) = 'dosen'
        ORDER BY id_users ASC;
    """)
    return render_template(
        'admin/dosen_list.html',
        active_page='dosen',
        daftar_dosen=rows
    )


@app.route('/admin/dosen/tambah', methods=['GET', 'POST'])
def admin_dosen_tambah():
    if request.method == 'POST':
        nidn = request.form.get('nidn', '').strip()[:11]
        nama = request.form.get('nama', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', 'dosen123').strip()
        if nidn and nama:
            conn = db.get_connection()
            try:
                with conn:
                    with conn.cursor() as cur:
                        cur.execute("""
                            INSERT INTO t_users (id_users, nama, password, email, role)
                            VALUES (%s, %s, %s, %s, 'dosen')
                            ON CONFLICT (id_users) DO UPDATE SET
                                nama = EXCLUDED.nama,
                                email = EXCLUDED.email;
                        """, (nidn, nama, password, email))
            finally:
                db.close_connection(conn)
        return redirect(url_for('admin_dosen'))
    return render_template('admin/dosen_form.html', active_page='dosen', mode='tambah', dsn=None)


@app.route('/admin/dosen/edit/<nidn>', methods=['GET', 'POST'])
def admin_dosen_edit(nidn):
    dsn = query_one("SELECT id_users AS nidn, nama, email FROM t_users WHERE id_users = %s;", (nidn,))
    if request.method == 'POST':
        nama = request.form.get('nama', '').strip()
        email = request.form.get('email', '').strip()
        conn = db.get_connection()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute("UPDATE t_users SET nama = %s, email = %s WHERE id_users = %s;", (nama, email, nidn))
        finally:
            db.close_connection(conn)
        return redirect(url_for('admin_dosen'))
    return render_template('admin/dosen_form.html', active_page='dosen', mode='edit', dsn=dsn)


@app.route('/admin/absensi')
def admin_absensi():
    rows = query_all("""
        SELECT j.id_jadwal AS id,
               j.nama_matkul AS matkul,
               COALESCE(u.nama, '-') AS dosen,
               '3' AS semester,
               COALESCE(TO_CHAR(MAX(a.tanggal), 'DD-MM-YYYY'), TO_CHAR(CURRENT_DATE, 'DD-MM-YYYY')) AS tanggal,
               TO_CHAR(j.jam_mulai, 'HH24:MI') AS waktu,
               COALESCE(j.ruang_kelas, '-') AS kelas,
               COUNT(a.id_absensi) AS total_mahasiswa
        FROM t_jadwal j
        LEFT JOIN t_users u ON j.id_users = u.id_users
        LEFT JOIN t_absensi a ON j.id_jadwal = a.id_jadwal
        GROUP BY j.id_jadwal, j.nama_matkul, u.nama, j.jam_mulai, j.ruang_kelas
        ORDER BY j.id_jadwal ASC;
    """)
    return render_template(
        'admin/absensi_list.html',
        active_page='absensi',
        daftar_absensi=rows
    )


@app.route('/admin/absensi/<absensi_id>')
@app.route('/admin/absensi/detail/<absensi_id>')
def admin_absensi_detail(absensi_id):
    info = query_one("""
        SELECT j.id_jadwal AS id,
               j.nama_matkul AS matkul,
               COALESCE(u.nama, '-') AS dosen,
               '3' AS semester,
               TO_CHAR(CURRENT_DATE, 'DD-MM-YYYY') AS tanggal,
               CONCAT(TO_CHAR(j.jam_mulai, 'HH24:MI'), ' - ', TO_CHAR(j.jam_selesai, 'HH24:MI')) AS waktu,
               COALESCE(j.ruang_kelas, '-') AS kelas
        FROM t_jadwal j
        LEFT JOIN t_users u ON j.id_users = u.id_users
        WHERE j.id_jadwal = %s;
    """, (absensi_id,))

    detail = query_all("""
        SELECT m.nim,
               m.nama,
               COALESCE(m.tingkat, '3') AS tingkat,
               COALESCE(a.status_kehadiran, 'Tidak Hadir') AS status,
               COALESCE(TO_CHAR(a.waktu_absen, 'HH24:MI'), '') AS waktu_absen
        FROM t_mahasiswa m
        LEFT JOIN t_absensi a ON m.nim = a.nim AND a.id_jadwal = %s
        ORDER BY m.nim ASC;
    """, (absensi_id,))

    if info:
        info['total_mahasiswa'] = len(detail)

    return render_template(
        'admin/absensi_detail.html',
        active_page='absensi',
        info=info,
        detail_kehadiran=detail
    )


@app.route('/admin/notifikasi')
def admin_notifikasi():
    rows = query_all("""
        SELECT COALESCE(p.jenis_kendala, 'Kendala Absensi') AS judul,
               COALESCE(p.status_pengaduan, 'Menunggu') AS waktu,
               CONCAT('NIM ', p.nim, ' (', COALESCE(m.nama, '-'), ') - ', COALESCE(p.jenis_kendala, '')) AS pesan
        FROM t_pengaduan p
        LEFT JOIN t_mahasiswa m ON p.nim = m.nim
        ORDER BY p.id_pengaduan DESC;
    """)
    return render_template(
        'admin/notifikasi.html',
        active_page='',
        daftar_notifikasi=rows
    )


@app.route('/dosen/beranda')
def dosen_beranda():
    tot_mhs = query_one("SELECT COUNT(*) AS total FROM t_mahasiswa;")['total']
    hadir = query_one("SELECT COUNT(DISTINCT nim) AS total FROM t_absensi WHERE tanggal = CURRENT_DATE;")['total']
    stats = {
        'total_mahasiswa': tot_mhs,
        'hadir': hadir,
        'tidak_hadir': max(tot_mhs - hadir, 0),
    }
    return render_template('dosen/beranda.html', active_page='beranda', stats=stats)


@app.route('/dosen/jadwal')
def dosen_jadwal():
    rows = query_all("""
        SELECT hari,
               CONCAT(TO_CHAR(jam_mulai, 'HH24.MI'), ' - ', TO_CHAR(jam_selesai, 'HH24.MI')) AS waktu,
               nama_matkul AS matkul,
               '3' AS semester,
               COALESCE(ruang_kelas, '-') AS ruang
        FROM t_jadwal
        ORDER BY id_jadwal ASC;
    """)
    return render_template('dosen/jadwal.html', active_page='jadwal', daftar_jadwal=rows)


@app.route('/dosen/mahasiswa')
def dosen_mahasiswa():
    rows = query_all("""
        SELECT nim, nama, tingkat, program_studi AS prodi,
               CASE WHEN face_embedding IS NOT NULL THEN 'Aman' ELSE 'Belum Foto' END AS status
        FROM t_mahasiswa
        ORDER BY nim ASC;
    """)
    return render_template('dosen/mahasiswa_list.html', active_page='mahasiswa', daftar_mahasiswa=rows)


@app.route('/dosen/absensi')
def dosen_absensi():
    rows = query_all("""
        SELECT a.id_absensi,
               a.nim,
               COALESCE(m.nama, a.nim) AS nama,
               COALESCE(j.nama_matkul, '-') AS matkul,
               TO_CHAR(a.tanggal, 'DD-MM-YYYY') AS tanggal,
               TO_CHAR(a.waktu_absen, 'HH24:MI') AS waktu,
               a.status_kehadiran AS status
        FROM t_absensi a
        LEFT JOIN t_mahasiswa m ON a.nim = m.nim
        LEFT JOIN t_jadwal j ON a.id_jadwal = j.id_jadwal
        ORDER BY a.tanggal DESC, a.waktu_absen DESC;
    """)
    return render_template('dosen/absensi_list.html', active_page='absensi', daftar_absensi=rows)


@app.route('/kamera/live')
def kamera_live():
    jadwal_aktif = db.dapatkan_jadwal_aktif()
    now = datetime.datetime.now()
    hari_map = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']

    if jadwal_aktif:
        matkul = jadwal_aktif['nama_matkul']
        ruang = jadwal_aktif['ruang_kelas']
        jam_str = f"{jadwal_aktif['jam_mulai'].strftime('%H.%M')} WIB"
    else:
        matkul = request.args.get('matkul', 'Computer Vision')
        ruang = request.args.get('ruang', 'Lab 1')
        jam_str = now.strftime('%H.%M WIB')

    durasi = int(request.args.get('durasi', 15))
    sesi = {
        'tanggal': f"{hari_map[now.weekday()]}, {now.strftime('%d-%m-%Y')}",
        'jam': jam_str,
        'dosen': 'Pak Anam',
        'matkul': f'{matkul} ({ruang})',
        'durasi': durasi
    }

    mhs_awal = query_one("SELECT nim, nama, program_studi AS prodi, tingkat FROM t_mahasiswa ORDER BY nim ASC LIMIT 1;")
    mahasiswa = mhs_awal or {
        'nama': 'Zaky Choirul Alfan',
        'nim': 'A320250001',
        'prodi': 'Rekayasa Perangkat Lunak',
        'tingkat': 'Semester 3'
    }
    return render_template('kamera/live_absensi.html', sesi=sesi, mahasiswa=mahasiswa)


@app.route('/api/absensi/catat', methods=['POST'])
def api_catat_absensi():
    """
    Endpoint API untuk mencatat absensi menggunakan save_absensi.py
    (id_absensi berbasis NIM mahasiswa, contoh: A3202500011).
    """
    data = request.get_json(silent=True) or request.form
    nim = (data.get('nim') or '').strip().upper()
    id_jadwal = (data.get('id_jadwal') or '').strip() or None

    if not nim:
        return jsonify({'status': 'error', 'pesan': 'NIM wajib diisi.'}), 400

    try:
        hasil = absensi_mod.save_absensi(nim=nim, id_jadwal=id_jadwal)
        return jsonify(hasil), 200
    except Exception as e:
        return jsonify({'status': 'error', 'pesan': str(e)}), 400


@app.route('/pelaporan', methods=['GET', 'POST'])
def pelaporan():
    terkirim = False
    if request.method == 'POST':
        nim = request.form.get('nim', '').strip().upper()
        jenis_kendala = request.form.get('jenis_kendala') or request.form.get('kendala') or 'Kendala Deteksi Wajah'
        jadwal = db.dapatkan_jadwal_aktif()
        id_jadwal = jadwal['id_jadwal'] if jadwal else None
        id_pengaduan = f"PG{uuid.uuid4().hex[:9].upper()}"

        if nim:
            conn = db.get_connection()
            try:
                with conn:
                    with conn.cursor() as cur:
                        cur.execute("""
                            INSERT INTO t_pengaduan (id_pengaduan, nim, id_jadwal, id_absensi, jenis_kendala, status_pengaduan)
                            VALUES (%s, %s, %s, NULL, %s, 'Menunggu');
                        """, (id_pengaduan, nim, id_jadwal, jenis_kendala))
                terkirim = True
            except Exception as e:
                print(f"[ERROR PELAPORAN] {e}")
            finally:
                db.close_connection(conn)
    return render_template('pelaporan.html', terkirim=terkirim)


if __name__ == '__main__':
    app.run(debug=True, port=5000)