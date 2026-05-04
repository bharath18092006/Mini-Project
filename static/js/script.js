function parseJsonScript(id) {
    const el = document.getElementById(id);
    if (!el) return null;
    try {
        return JSON.parse(el.textContent);
    } catch (error) {
        console.error(`Invalid JSON at ${id}`, error);
        return null;
    }
}

function initGSAP() {
    if (!window.gsap) return;
    gsap.from(".hero h1, .hero p, .hero .btn", {
        y: 22,
        opacity: 0,
        duration: 0.85,
        ease: "power2.out",
        stagger: 0.12,
    });
    gsap.from(".stat-card", {
        y: 16,
        opacity: 0,
        duration: 0.65,
        ease: "power2.out",
        stagger: 0.08,
        delay: 0.15,
    });
    gsap.from(".feature-card, .work-card, .metric-card", {
        y: 24,
        opacity: 0,
        duration: 0.8,
        ease: "power2.out",
        stagger: 0.08,
        delay: 0.2,
    });
}

function initCounters() {
    document.querySelectorAll(".counter").forEach((counter) => {
        const target = Number(counter.dataset.target || 0);
        const decimals = Number.isInteger(target) ? 0 : 2;
        let start = 0;
        const step = target / 60;
        const timer = setInterval(() => {
            start += step;
            if (start >= target) {
                counter.textContent = target.toFixed(decimals);
                clearInterval(timer);
                return;
            }
            counter.textContent = start.toFixed(decimals);
        }, 20);
    });
}

function initRippleButtons() {
    document.querySelectorAll(".ripple-btn").forEach((button) => {
        button.addEventListener("click", (event) => {
            const circle = document.createElement("span");
            const radius = Math.max(button.clientWidth, button.clientHeight);
            const rect = button.getBoundingClientRect();
            circle.style.width = `${radius}px`;
            circle.style.height = `${radius}px`;
            circle.style.left = `${event.clientX - rect.left - radius / 2}px`;
            circle.style.top = `${event.clientY - rect.top - radius / 2}px`;
            circle.classList.add("ripple");
            const oldRipple = button.querySelector(".ripple");
            if (oldRipple) oldRipple.remove();
            button.appendChild(circle);
        });
    });
}

function initParticles() {
    const canvas = document.getElementById("particleCanvas");
    if (!canvas) return;

    const ctx = canvas.getContext("2d");
    const particles = [];

    function resize() {
        canvas.width = canvas.clientWidth;
        canvas.height = canvas.clientHeight;
    }

    function createParticles() {
        particles.length = 0;
        for (let i = 0; i < 42; i += 1) {
            particles.push({
                x: Math.random() * canvas.width,
                y: Math.random() * canvas.height,
                radius: Math.random() * 2 + 0.6,
                speedX: Math.random() * 0.5 - 0.25,
                speedY: Math.random() * 0.5 - 0.25,
            });
        }
    }

    function draw() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        particles.forEach((p) => {
            p.x += p.speedX;
            p.y += p.speedY;
            if (p.x < 0 || p.x > canvas.width) p.speedX *= -1;
            if (p.y < 0 || p.y > canvas.height) p.speedY *= -1;
            ctx.beginPath();
            ctx.arc(p.x, p.y, p.radius, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(0, 198, 255, 0.6)";
            ctx.fill();
        });
        requestAnimationFrame(draw);
    }

    resize();
    createParticles();
    draw();
    window.addEventListener("resize", () => {
        resize();
        createParticles();
    });
}

function chartDefaults() {
    Chart.defaults.color = "#4f5a66";
    Chart.defaults.borderColor = "rgba(45, 60, 78, 0.12)";
    Chart.defaults.font.family = "Nunito Sans, sans-serif";
}

function initVisualizationCharts() {
    const data = parseJsonScript("visualization-data");
    if (!data || typeof Chart === "undefined") return;
    chartDefaults();

    const statesEl = document.getElementById("statesBarChart");
    const yearlyEl = document.getElementById("yearlyLineChart");
    const monthlyEl = document.getElementById("monthlyLineChart");
    const pollutantEl = document.getElementById("pollutantRadarChart");

    const seriesColors = {
        so2: "#f06464",
        no2: "#50c3bb",
        pm25: "#52aecb",
    };

    const sharedLegend = {
        position: "top",
        labels: { boxWidth: 40, usePointStyle: false },
    };

    const sharedChartOptions = {
        responsive: true,
        maintainAspectRatio: false,
        layout: { padding: { top: 4, right: 8, bottom: 0, left: 8 } },
    };

    const sharedScales = {
        x: {
            grid: { color: "rgba(40, 58, 79, 0.1)" },
            ticks: { autoSkip: true, maxRotation: 22, minRotation: 0 },
        },
        y: {
            beginAtZero: true,
            grid: { color: "rgba(40, 58, 79, 0.1)" },
            title: { display: true, text: "Concentration (ug/m3)" },
        },
    };

    if (statesEl) {
        new Chart(statesEl, {
            type: "bar",
            data: {
                labels: data.top_states_labels,
                datasets: [
                    {
                        label: "SO2 (ug/m3)",
                        data: data.top_states_so2,
                        backgroundColor: "rgba(240, 100, 100, 0.6)",
                        borderColor: seriesColors.so2,
                        borderWidth: 1.1,
                    },
                    {
                        label: "NO2 (ug/m3)",
                        data: data.top_states_no2,
                        backgroundColor: "rgba(80, 195, 187, 0.6)",
                        borderColor: seriesColors.no2,
                        borderWidth: 1.1,
                    },
                    {
                        label: "PM2.5 (ug/m3)",
                        data: data.top_states_pm25,
                        backgroundColor: "rgba(82, 174, 203, 0.7)",
                        borderColor: seriesColors.pm25,
                        borderWidth: 1.1,
                    },
                ],
            },
            options: {
                ...sharedChartOptions,
                animation: { duration: 1400, easing: "easeOutQuart" },
                scales: sharedScales,
                plugins: { legend: sharedLegend },
            },
        });
    }

    if (yearlyEl) {
        new Chart(yearlyEl, {
            type: "line",
            data: {
                labels: data.year_labels,
                datasets: [
                    {
                        label: "SO2 (ug/m3)",
                        data: data.year_so2,
                        borderColor: seriesColors.so2,
                        backgroundColor: "rgba(240, 100, 100, 0.2)",
                        fill: true,
                        tension: 0.35,
                        pointRadius: 2.8,
                    },
                    {
                        label: "NO2 (ug/m3)",
                        data: data.year_no2,
                        borderColor: seriesColors.no2,
                        backgroundColor: "rgba(80, 195, 187, 0.2)",
                        fill: true,
                        tension: 0.35,
                        pointRadius: 2.8,
                    },
                    {
                        label: "PM2.5 (ug/m3)",
                        data: data.year_pm25,
                        borderColor: seriesColors.pm25,
                        backgroundColor: "rgba(82, 174, 203, 0.18)",
                        fill: true,
                        tension: 0.15,
                        pointRadius: 2.8,
                    },
                ],
            },
            options: {
                ...sharedChartOptions,
                animation: { duration: 1300 },
                scales: {
                    ...sharedScales,
                    x: {
                        ...sharedScales.x,
                        title: { display: true, text: "Year" },
                    },
                    y: {
                        ...sharedScales.y,
                        title: { display: true, text: "Average Concentration (ug/m3)" },
                    },
                },
                plugins: { legend: sharedLegend },
            },
        });
    }

    if (monthlyEl) {
        new Chart(monthlyEl, {
            type: "line",
            data: {
                labels: data.month_labels,
                datasets: [
                    {
                        label: "SO2 (ug/m3)",
                        data: data.month_so2,
                        borderColor: seriesColors.so2,
                        backgroundColor: "rgba(240, 100, 100, 0.15)",
                        fill: true,
                        tension: 0.35,
                        pointRadius: 4,
                    },
                    {
                        label: "NO2 (ug/m3)",
                        data: data.month_no2,
                        borderColor: seriesColors.no2,
                        backgroundColor: "rgba(80, 195, 187, 0.15)",
                        fill: true,
                        tension: 0.35,
                        pointRadius: 4,
                    },
                    {
                        label: "PM2.5 (ug/m3)",
                        data: data.month_pm25,
                        borderColor: seriesColors.pm25,
                        backgroundColor: "rgba(82, 174, 203, 0.15)",
                        fill: true,
                        tension: 0.1,
                        pointRadius: 4,
                    },
                ],
            },
            options: {
                ...sharedChartOptions,
                animation: { duration: 1300 },
                scales: {
                    ...sharedScales,
                    x: {
                        ...sharedScales.x,
                        title: { display: true, text: "Month" },
                    },
                    y: {
                        ...sharedScales.y,
                        title: { display: true, text: "Average Concentration (ug/m3)" },
                    },
                },
                plugins: { legend: sharedLegend },
            },
        });
    }

    if (pollutantEl) {
        new Chart(pollutantEl, {
            type: "radar",
            data: {
                labels: data.radar_labels,
                datasets: [
                    {
                        label: "SO2",
                        data: data.radar_stats.SO2,
                        borderColor: seriesColors.so2,
                        backgroundColor: "rgba(240, 100, 100, 0.14)",
                        pointRadius: 3,
                    },
                    {
                        label: "NO2",
                        data: data.radar_stats.NO2,
                        borderColor: seriesColors.no2,
                        backgroundColor: "rgba(80, 195, 187, 0.14)",
                        pointRadius: 3,
                    },
                    {
                        label: "PM2.5",
                        data: data.radar_stats["PM2.5"],
                        borderColor: seriesColors.pm25,
                        backgroundColor: "rgba(82, 174, 203, 0.14)",
                        pointRadius: 3,
                    },
                ],
            },
            options: {
                ...sharedChartOptions,
                animation: { duration: 1250 },
                scales: {
                    r: {
                        suggestedMin: 0,
                        grid: { color: "rgba(40, 58, 79, 0.15)" },
                        angleLines: { color: "rgba(40, 58, 79, 0.15)" },
                    },
                },
                plugins: { legend: sharedLegend },
            },
        });
    }
}

function initPredictionChart() {
    const data = parseJsonScript("prediction-data");
    const chartEl = document.getElementById("predictionDonutChart");
    if (!data || !chartEl || typeof Chart === "undefined") return;
    chartDefaults();

    new Chart(chartEl, {
        type: "doughnut",
        data: {
            labels: Object.keys(data),
            datasets: [{
                data: Object.values(data),
                backgroundColor: ["#f16f6f", "#4ec5bc", "#58adc9", "#f88a3a", "#8ecabb"],
                borderColor: ["#ef5959", "#40bdb3", "#479fba", "#f07a1f", "#7ebfae"],
                borderWidth: 2,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: "48%",
            animation: { duration: 1200 },
            plugins: {
                legend: {
                    position: "bottom",
                    labels: {
                        boxWidth: 26,
                        padding: 14,
                    },
                },
            },
        },
    });
}

function initPredictionToast() {
    const toast = document.querySelector(".pred-toast");
    if (!toast) return;
    window.setTimeout(() => {
        toast.style.transition = "opacity 0.25s ease";
        toast.style.opacity = "0";
        window.setTimeout(() => toast.remove(), 280);
    }, 2600);
}

document.addEventListener("DOMContentLoaded", () => {
    initGSAP();
    initCounters();
    initRippleButtons();
    initParticles();
    initVisualizationCharts();
    initPredictionChart();
    initPredictionToast();
});
