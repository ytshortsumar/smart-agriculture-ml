/* Crop clustering page: /api/clustering/results and SVG dendrogram from /api/clustering/dendrogram */

document.addEventListener("DOMContentLoaded", function () {
    const errorAlert = document.getElementById("clusteringErrorAlert");
    const silhouetteEl = document.getElementById("silhouetteScoreVal");
    const daviesEl = document.getElementById("daviesBouldinVal");
    const summaryGrid = document.getElementById("clusterSummaryGrid");
    const tableBody = document.getElementById("clusterTableBody");
    const filterSelect = document.getElementById("clusterFilter");
    const dendrogramContainer = document.getElementById("dendrogramContainer");

    let allAssignments = [];

    function renderAssignmentsTable(filterValue) {
        const filtered =
            filterValue === "all"
                ? allAssignments
                : allAssignments.filter(function (row) {
                      return String(row.cluster_id) === String(filterValue);
                  });

        if (filtered.length === 0) {
            tableBody.innerHTML =
                '<tr><td colspan="6" class="muted-text">No crops match this cluster filter.</td></tr>';
            return;
        }

        tableBody.innerHTML = filtered
            .map(function (row) {
                return (
                    "<tr>" +
                    "<td>" + escapeHtml(row.crop) + "</td>" +
                    "<td>" + escapeHtml(row.crop_group) + "</td>" +
                    '<td><span class="badge badge-neutral">Cluster ' + row.cluster_id + "</span></td>" +
                    "<td>" + formatNumber(row.mean_area_ha, 2) + "</td>" +
                    "<td>" + formatNumber(row.mean_yield_kg_per_ha, 2) + "</td>" +
                    "<td>" + formatNumber(row.yield_std_kg_per_ha, 2) + "</td>" +
                    "</tr>"
                );
            })
            .join("");
    }

    function renderClusterSummaries(summaries) {
        summaryGrid.innerHTML = (summaries || [])
            .map(function (cs) {
                return (
                    '<article class="card kpi-card">' +
                    '<span class="kpi-label">Cluster ' + cs.cluster_id + "</span>" +
                    '<strong class="kpi-value">' + cs.crop_count + " crops</strong>" +
                    '<span class="kpi-sub">Mean Area: ' + formatNumber(cs.mean_area_ha, 2) + " ha</span>" +
                    '<span class="kpi-sub">Mean Yield: ' + formatNumber(cs.mean_yield_kg_per_ha, 2) + " kg/ha</span>" +
                    "</article>"
                );
            })
            .join("");
    }

    function renderSvgDendrogram(dendro) {
        const icoord = dendro.icoord || [];
        const dcoord = dendro.dcoord || [];
        const labels = dendro.ivl || [];
        const nLeaves = labels.length;

        if (nLeaves === 0 || icoord.length === 0) {
            dendrogramContainer.innerHTML =
                '<div class="empty-state-box">No dendrogram linkage data available.</div>';
            return;
        }

        const marginLeft = 65;
        const marginRight = 25;
        const marginTop = 20;
        const plotHeight = 280;
        const marginBottom = 195;
        const plotWidth = Math.max(1150, nLeaves * 16);
        const svgWidth = marginLeft + plotWidth + marginRight;
        const svgHeight = marginTop + plotHeight + marginBottom;

        const maxX = nLeaves * 10;
        let maxY = 0;
        dcoord.forEach(function (pair) {
            pair.forEach(function (v) {
                if (v > maxY) maxY = v;
            });
        });
        maxY = maxY > 0 ? maxY * 1.08 : 1;

        function mapX(x) {
            return marginLeft + (x / maxX) * plotWidth;
        }
        function mapY(y) {
            return marginTop + plotHeight - (y / maxY) * plotHeight;
        }

        const svgParts = [];
        svgParts.push(
            '<svg xmlns="http://www.w3.org/2000/svg" width="' +
                svgWidth +
                '" height="' +
                svgHeight +
                '" role="img" aria-label="Hierarchical clustering dendrogram">'
        );

        // Y-axis line and ticks
        svgParts.push(
            '<line x1="' + marginLeft + '" y1="' + marginTop + '" x2="' + marginLeft + '" y2="' + (marginTop + plotHeight) + '" stroke="#525E55" stroke-width="1"/>'
        );
        for (let i = 0; i <= 4; i++) {
            const val = (maxY * i) / 4;
            const yPos = mapY(val);
            svgParts.push(
                '<line x1="' + (marginLeft - 5) + '" y1="' + yPos + '" x2="' + marginLeft + '" y2="' + yPos + '" stroke="#525E55" stroke-width="1"/>'
            );
            svgParts.push(
                '<text x="' + (marginLeft - 8) + '" y="' + (yPos + 4) + '" text-anchor="end" font-size="11" fill="#525E55">' +
                    val.toFixed(1) +
                    "</text>"
            );
        }

        // Y-axis label "Distance"
        svgParts.push(
            '<text x="16" y="' + (marginTop + plotHeight / 2) + '" transform="rotate(-90 16 ' + (marginTop + plotHeight / 2) + ')" text-anchor="middle" font-size="12" font-weight="600" fill="#244A32">Distance</text>'
        );

        // Dendrogram branches from SciPy icoord / dcoord
        for (let i = 0; i < icoord.length; i++) {
            const xs = icoord[i];
            const ys = dcoord[i];
            const pts =
                mapX(xs[0]).toFixed(1) + "," + mapY(ys[0]).toFixed(1) + " " +
                mapX(xs[1]).toFixed(1) + "," + mapY(ys[1]).toFixed(1) + " " +
                mapX(xs[2]).toFixed(1) + "," + mapY(ys[2]).toFixed(1) + " " +
                mapX(xs[3]).toFixed(1) + "," + mapY(ys[3]).toFixed(1);
            svgParts.push(
                '<polyline fill="none" stroke="#244A32" stroke-width="1.4" points="' + pts + '"/>'
            );
        }

        // Leaf crop labels (rotated for readability)
        const labelBaseY = marginTop + plotHeight + 8;
        labels.forEach(function (label, idx) {
            const xPos = mapX(5 + idx * 10);
            const shortLabel = label.length > 26 ? label.slice(0, 24) + "..." : label;
            svgParts.push(
                '<text x="' + xPos.toFixed(1) + '" y="' + labelBaseY + '" transform="rotate(65 ' + xPos.toFixed(1) + " " + labelBaseY + ')" text-anchor="start" font-size="10.5" fill="#1F2A22">' +
                    escapeHtml(shortLabel) +
                    "</text>"
            );
        });

        svgParts.push("</svg>");
        dendrogramContainer.innerHTML = svgParts.join("");
    }

    async function loadClusteringData() {
        try {
            const [resResp, denResp] = await Promise.all([
                fetch("/api/clustering/results"),
                fetch("/api/clustering/dendrogram"),
            ]);
            const resBody = await resResp.json();
            const denBody = await denResp.json();

            if (!resResp.ok || !resBody.success) {
                throw new Error(resBody.message || "Failed to load clustering results.");
            }
            if (!denResp.ok || !denBody.success) {
                throw new Error(denBody.message || "Failed to load dendrogram data.");
            }

            const resData = resBody.data;
            silhouetteEl.textContent = Number(resData.metrics.silhouette_score).toFixed(4);
            daviesEl.textContent = Number(resData.metrics.davies_bouldin_index).toFixed(4);

            renderClusterSummaries(resData.cluster_summaries);
            allAssignments = resData.crop_assignments || [];
            renderAssignmentsTable(filterSelect ? filterSelect.value : "all");
            renderSvgDendrogram(denBody.data.dendrogram);
        } catch (err) {
            showAlert(errorAlert, "Error loading clustering data: " + err.message);
        }
    }

    if (filterSelect) {
        filterSelect.addEventListener("change", function () {
            renderAssignmentsTable(filterSelect.value);
        });
    }

    loadClusteringData();
});
