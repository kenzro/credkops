-- Buat database dan gunakan
CREATE DATABASE IF NOT EXISTS koperasi_kredit
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE koperasi_kredit;

-- Tabel anggota: data profil anggota + kredensial akun login
CREATE TABLE IF NOT EXISTS anggota (
  id INT AUTO_INCREMENT PRIMARY KEY,
  id_anggota VARCHAR(32) NOT NULL UNIQUE,
  username VARCHAR(50) NOT NULL UNIQUE,
  password_hash VARCHAR(255) NOT NULL,
  role ENUM('anggota', 'admin') NOT NULL DEFAULT 'anggota',
  nama_lengkap VARCHAR(100) NOT NULL,
  usia TINYINT UNSIGNED NOT NULL,
  gender ENUM('female', 'male') NOT NULL,
  pendidikan ENUM('High School', 'Associate', 'Bachelor', 'Master', 'Doctorate') NOT NULL,
  penghasilan_bulanan BIGINT UNSIGNED NOT NULL,
  skor_kredit_internal SMALLINT UNSIGNED NOT NULL DEFAULT 630,
  saldo_tabungan BIGINT UNSIGNED NOT NULL DEFAULT 30000,
  nilai_agunan BIGINT UNSIGNED NOT NULL DEFAULT 100000,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB;

-- Tabel transaksi_tabungan: riwayat mutasi saldo bulanan per anggota (12 bulan)
CREATE TABLE IF NOT EXISTS transaksi_tabungan (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  anggota_id INT NOT NULL,
  periode_bulan DATE NOT NULL,
  bulan_label VARCHAR(20) NOT NULL,
  jenis_transaksi ENUM('setoran', 'penarikan', 'bunga', 'saldo_awal') NOT NULL DEFAULT 'setoran',
  nominal_mutasi BIGINT NOT NULL,
  saldo_akhir BIGINT UNSIGNED NOT NULL,
  keterangan VARCHAR(255) NULL,
  is_simulasi TINYINT(1) NOT NULL DEFAULT 1,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_transaksi_anggota
    FOREIGN KEY (anggota_id) REFERENCES anggota(id)
    ON DELETE CASCADE,
  UNIQUE KEY uq_anggota_periode (anggota_id, periode_bulan),
  INDEX idx_transaksi_anggota_periode (anggota_id, periode_bulan)
) ENGINE=InnoDB;

-- Tabel pengajuan_kredit: riwayat pengajuan kredit per akun beserta hasil prediksi ML
CREATE TABLE IF NOT EXISTS pengajuan_kredit (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  anggota_id INT NOT NULL,
  usia TINYINT UNSIGNED NOT NULL,
  gender ENUM('female', 'male') NOT NULL,
  pendidikan ENUM('High School', 'Associate', 'Bachelor', 'Master', 'Doctorate') NOT NULL,
  penghasilan_bulanan BIGINT UNSIGNED NOT NULL,
  jumlah_pinjaman BIGINT UNSIGNED NOT NULL,
  tenor_bulan SMALLINT UNSIGNED NOT NULL DEFAULT 36,
  skor_kredit_internal SMALLINT UNSIGNED NOT NULL,
  saldo_tabungan BIGINT UNSIGNED NOT NULL,
  nilai_agunan BIGINT UNSIGNED NOT NULL,
  rasio_pinjaman_ke_tabungan DECIMAL(10, 4) NOT NULL,
  rasio_cicilan_ke_penghasilan DECIMAL(10, 4) NOT NULL,
  hasil_prediksi ENUM('Layak', 'Ditolak') NOT NULL,
  target_prediksi TINYINT(1) NOT NULL,
  probabilitas_layak DECIMAL(6, 4) NOT NULL,
  status_pinjaman ENUM('belum_lunas', 'lunas', 'ditolak') NOT NULL DEFAULT 'ditolak',
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_pengajuan_anggota
    FOREIGN KEY (anggota_id) REFERENCES anggota(id)
    ON DELETE CASCADE,
  INDEX idx_pengajuan_anggota_created (anggota_id, created_at)
) ENGINE=InnoDB;
