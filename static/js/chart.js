/* Visualisasi Chart.js (mengikuti disiplin Data Viz: garis tipis 2px, grid rambut, skala mulai nol) */

(function () {
  if (typeof Chart !== "undefined") {
    Chart.defaults.font.family = '"Plus Jakarta Sans", ui-sans-serif, system-ui, sans-serif';
    Chart.defaults.font.size = 12;
    Chart.defaults.color = "#4b4646";
  }

  function formatRupiahJs(val) {
    const num = Math.round(Number(val) || 0);
    return "Rp" + num.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ".");
  }

  let savingsChartInstance = null;
  let comparisonChartInstance = null;

  function renderSavingsLineChart(historyData, forecastData) {
    const canvas = document.getElementById("savingsForecastChart");
    if (!canvas || typeof Chart === "undefined") return;

    const labels = [
      ...historyData.map((d) => d.bulan_label),
      ...forecastData.map((d) => d.bulan_label + " (Prediksi)"),
    ];

    const historySeries = [
      ...historyData.map((d) => d.saldo_rupiah_angka),
      ...forecastData.map(() => null),
    ];

    const forecastSeries = historyData.map((_, idx) =>
      idx === historyData.length - 1
        ? historyData[historyData.length - 1].saldo_rupiah_angka
        : null
    );
    forecastData.forEach((d) => forecastSeries.push(d.saldo_rupiah_angka));

    if (savingsChartInstance) {
      savingsChartInstance.destroy();
    }

    savingsChartInstance = new Chart(canvas.getContext("2d"), {
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: "Riwayat 12 bulan (sintetis/aktual)",
            data: historySeries,
            borderColor: "#b8142c",
            backgroundColor: "rgba(184, 20, 44, 0.06)",
            borderWidth: 2,
            tension: 0.2,
            fill: true,
            pointRadius: 3,
            pointHoverRadius: 5,
            pointBackgroundColor: "#b8142c",
          },
          {
            label: "Prediksi ke depan (regresi ML)",
            data: forecastSeries,
            borderColor: "#d9485b",
            backgroundColor: "transparent",
            borderWidth: 2,
            borderDash: [6, 5],
            tension: 0.2,
            fill: false,
            pointRadius: 4,
            pointHoverRadius: 6,
            pointStyle: "rectRot",
            pointBackgroundColor: "#fffbfa",
            pointBorderColor: "#b8142c",
            pointBorderWidth: 2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: {
            position: "top",
            align: "start",
            labels: { usePointStyle: true, boxWidth: 8, padding: 14 },
          },
          tooltip: {
            callbacks: {
              label: function (ctx) {
                if (ctx.parsed.y === null) return null;
                return ctx.dataset.label + ": " + formatRupiahJs(ctx.parsed.y);
              },
            },
          },
        },
        scales: {
          x: {
            grid: { display: false },
            border: { color: "#e3dada" },
          },
          y: {
            beginAtZero: false,
            grid: { color: "#ece6e6", lineWidth: 1 },
            border: { display: false },
            ticks: {
              maxTicksLimit: 5,
              callback: function (value) {
                return formatRupiahJs(value);
              },
            },
          },
        },
      },
    });
  }

  function renderComparisonBarChart(comparison) {
    const canvas = document.getElementById("savingsLoanComparisonChart");
    if (!canvas || typeof Chart === "undefined") return;

    if (comparisonChartInstance) {
      comparisonChartInstance.destroy();
    }

    comparisonChartInstance = new Chart(canvas.getContext("2d"), {
      type: "bar",
      data: {
        labels: [
          "Saldo saat ini",
          "Proyeksi akhir",
          "Pinjaman terakhir",
        ],
        datasets: [
          {
            label: "Nilai (Rupiah)",
            data: [
              comparison.saldo_tabungan_rp_angka,
              comparison.proyeksi_akhir_rp_angka,
              comparison.jumlah_pinjaman_rp_angka,
            ],
            backgroundColor: ["#b8142c", "#d96b78", "#2d2626"],
            borderRadius: { topLeft: 2, topRight: 2, bottomLeft: 0, bottomRight: 0 },
            maxBarThickness: 28,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: function (ctx) {
                return formatRupiahJs(ctx.parsed.y);
              },
            },
          },
        },
        scales: {
          x: {
            grid: { display: false },
            border: { color: "#e3dada" },
          },
          y: {
            beginAtZero: true,
            grid: { color: "#ece6e6", lineWidth: 1 },
            border: { display: false },
            ticks: {
              maxTicksLimit: 5,
              callback: function (value) {
                return formatRupiahJs(value);
              },
            },
          },
        },
      },
    });
  }

  function updateForecastTable(forecastData) {
    const tbody = document.getElementById("forecastTableBody");
    const kpiEl = document.getElementById("kpiProyeksiAkhir");
    const kpiSubEl = document.getElementById("kpiProyeksiBulan");
    if (kpiEl && forecastData.length > 0) {
      const last = forecastData[forecastData.length - 1];
      kpiEl.textContent = last.saldo_rupiah;
      if (kpiSubEl) {
        kpiSubEl.textContent = "Proyeksi " + forecastData.length + " bulan (" + last.bulan_label + ")";
      }
    }
    if (!tbody) return;
    tbody.innerHTML = forecastData
      .map(
        (item) => `
        <tr>
          <td>Bulan +${item.bulan_ke}</td>
          <td>${item.bulan_label}</td>
          <td class="text-end">${item.saldo_csv.toLocaleString("id-ID")}</td>
          <td class="text-end fw-bold text-kops">${item.saldo_rupiah}</td>
        </tr>`
      )
      .join("");
  }

  window.initDashboardCharts = function (initialData) {
    renderSavingsLineChart(initialData.history, initialData.forecast);
    renderComparisonBarChart(initialData.comparison);

    const horizonSelect = document.getElementById("horizonSelect");
    if (horizonSelect) {
      horizonSelect.addEventListener("change", async function () {
        const horizon = this.value;
        try {
          const resp = await fetch("/api/tabungan/prediksi?horizon=" + encodeURIComponent(horizon));
          if (!resp.ok) return;
          const data = await resp.json();
          renderSavingsLineChart(data.history, data.forecast);
          renderComparisonBarChart(data.comparison);
          updateForecastTable(data.forecast);
        } catch (err) {
          console.error("Gagal memuat ulang prediksi tabungan:", err);
        }
      });
    }
  };

  window.initRupiahPreviews = function () {
    document.querySelectorAll("[data-rupiah-preview]").forEach(function (input) {
      const targetId = input.getAttribute("data-rupiah-preview");
      const targetEl = document.getElementById(targetId);
      if (!targetEl) return;

      const update = function () {
        const val = Number(input.value);
        if (!Number.isFinite(val) || val < 0) {
          targetEl.textContent = "Tampilan UI (×100): -";
        } else {
          targetEl.textContent = "Tampilan UI (×100): " + formatRupiahJs(val * 100);
        }
      };

      input.addEventListener("input", update);
      update();
    });
  };

  document.addEventListener("DOMContentLoaded", function () {
    window.initRupiahPreviews();
  });
})();
