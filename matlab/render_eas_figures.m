% =========================================================================
% RENDER VISUALISASI FIGURE PUBLIKASI EAS SMARTWASTE CLASSIFIER (6 FIGURE)
% Kelompok: Surya Maulana Akhmad (240411100160) & Reno Syaelendra (240411100020)
% =========================================================================
if ~exist('easModel', 'var')
    load('eas_workspace_full.mat');
end

tmpOut = fullfile(tempdir, 'eas_figs');
if ~exist(tmpOut, 'dir'), mkdir(tmpOut); end

nCats = numel(cats);
modelKeys  = {'SVM', 'KNN', 'MLP'};
modelShort = {'SVM (ECOC RBF)', 'k-NN (k=5 Cosine)', 'MLP (Neural Net)'};
bestKey = easModel.bestModelKey;
bestEv  = easModel.modelEval.(bestKey);

% -------------------------------------------------------------------------
% Figure 1: Tahap 1 & 2 - Pipeline Terintegrasi Lintas 5 Kelas SmartWaste
%           (Baris 1: Original | Baris 2: Hybrid Enh | Baris 3: Seg Mask | Baris 4: Overlay ROI+Skel)
% -------------------------------------------------------------------------
f1 = figure('Name', 'Fig 1: Pipeline End-to-End 5 Kelas', 'Color', 'w', ...
    'Position', [30 30 1350 920]);
t1 = tiledlayout(4, 5, 'Padding', 'compact', 'TileSpacing', 'compact');
title(t1, {'Alur Pengolahan Terintegrasi SmartWaste Classifier pada 5 Kelas Sampah', ' '}, ...
    'FontSize', 12, 'FontWeight', 'bold');

for ci = 1:nCats
    sv = sampleVis{ci};
    nexttile(ci); imshow(sv.Iorig);
    title(sprintf('Original: %s', sv.className), 'FontSize', 9.5, 'FontWeight', 'bold');

    nexttile(5 + ci); imshow(sv.Ihyb);
    title(sprintf('Hybrid Enh (E=%.2f)', sv.enhInfo.entHyb), 'FontSize', 9);

    nexttile(10 + ci); imshow(sv.BW_clean);
    title(sprintf('Seg+Morph (%.1f%%)', sv.segInfo.areaPct), 'FontSize', 9);

    nexttile(15 + ci); imshow(sv.Ioverlay);
    title(sprintf('ROI+Skel (dE=%.1f)', sv.segInfo.deltaE), 'FontSize', 9);
end
exportgraphics(f1, fullfile(tmpOut, 'eas_fig1_pipeline_5kelas.png'), 'Resolution', 180);
close(f1);

% -------------------------------------------------------------------------
% Figure 2: Perbandingan Kuantitatif Tahap 1 (Enhancement) & Tahap 2 (Otsu vs Hybrid Seg)
% -------------------------------------------------------------------------
f2 = figure('Name', 'Fig 2: Evaluasi Enhancement & Segmentasi', 'Color', 'w', ...
    'Position', [40 40 1280 500]);
t2 = tiledlayout(1, 2, 'Padding', 'loose', 'TileSpacing', 'loose');
title(t2, {'Evaluasi Kuantitatif Tahap 1 (Enhancement) dan Tahap 2 (Segmentasi & Morfologi)', ' '}, ...
    'FontSize', 11.5, 'FontWeight', 'bold');

nexttile(1);
enhVals = [mean(enhEntOrig), mean(enhEntHyb); ...
           mean(enhStdOrig)/10, mean(enhStdHyb)/10; ...
           mean(enhGrdOrig)/10, mean(enhGrdHyb)/10];
b1 = bar(enhVals, 'grouped');
b1(1).FaceColor = [0.60 0.65 0.72];
b1(2).FaceColor = [0.13 0.45 0.78];
set(gca, 'XTickLabel', {'Entropy (bit)', 'Std Dev (/10)', 'Gradient (/10)'}, 'FontSize', 9.5);
ylabel('Nilai Rata-Rata (200 Citra)', 'FontWeight', 'bold');
title('Tahap 1: Original vs Hybrid Enhancement', 'FontSize', 10.5, 'FontWeight', 'bold');
ylim([0 max(enhVals(:)) * 1.25]);
grid on;
legend({'Original', 'Hybrid Enhancement (M1+M2)'}, 'Location', 'northoutside', 'Orientation', 'horizontal');
for bi = 1:2
    xEnd = b1(bi).XEndPoints;
    yEnd = b1(bi).YEndPoints;
    for k = 1:numel(xEnd)
        text(xEnd(k), yEnd(k) + 0.2, sprintf('%.2f', yEnd(k)), ...
            'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontSize', 8.5, 'FontWeight', 'bold');
    end
end

nexttile(2);
% Tampilkan perbandingan fragmentasi (Connected Components) Otsu vs Hybrid Clean
% dan peningkatan PSNR Restorasi Noise Campuran
barPsnr = [mean(psnrNoisy), mean(psnrRest); mean(segCcOtsu), mean(segCcClean)];
b2 = bar(barPsnr, 'grouped');
b2(1).FaceColor = [0.85 0.38 0.25];
b2(2).FaceColor = [0.15 0.62 0.40];
set(gca, 'XTickLabel', {'PSNR Restorasi (dB)', 'Avg Connected Comp'}, 'FontSize', 9.5);
ylabel('Nilai Metrik', 'FontWeight', 'bold');
title('Restorasi Noise (M2) & Reduksi Fragmentasi (M3-M4)', 'FontSize', 10.5, 'FontWeight', 'bold');
ylim([0 max(barPsnr(:)) * 1.25]);
grid on;
legend({'Sebelum (Noisy / Otsu Mentah)', 'Sesudah (Hybrid Restorasi / M4 Clean)'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal');
for bi = 1:2
    xEnd = b2(bi).XEndPoints;
    yEnd = b2(bi).YEndPoints;
    for k = 1:numel(xEnd)
        text(xEnd(k), yEnd(k) + 0.5, sprintf('%.2f', yEnd(k)), ...
            'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontSize', 8.5, 'FontWeight', 'bold');
    end
end
exportgraphics(f2, fullfile(tmpOut, 'eas_fig2_stage12_metrics.png'), 'Resolution', 180);
close(f2);

% -------------------------------------------------------------------------
% Figure 3: Studi Ablasi (Kontribusi Enhancement & Setiap Domain Fitur)
% -------------------------------------------------------------------------
f3 = figure('Name', 'Fig 3: Studi Ablasi Fitur & Enhancement', 'Color', 'w', ...
    'Position', [40 40 1200 540]);
abKeys = {'Orig_Color','Hyb_Color','Orig_Texture','Hyb_Texture', ...
          'Orig_Region','Hyb_Region','Orig_Fusion','Hyb_Fusion'};
abLabels = {'Color\n(21)', 'Texture\n(24)', 'Region\n(12)', 'Fusion All\n(57)'};
origAccs = [ablationRes.Orig_Color.accTest, ablationRes.Orig_Texture.accTest, ...
            ablationRes.Orig_Region.accTest, ablationRes.Orig_Fusion.accTest] * 100;
hybAccs  = [ablationRes.Hyb_Color.accTest, ablationRes.Hyb_Texture.accTest, ...
            ablationRes.Hyb_Region.accTest, ablationRes.Hyb_Fusion.accTest] * 100;
hybCV    = [ablationRes.Hyb_Color.cvMean, ablationRes.Hyb_Texture.cvMean, ...
            ablationRes.Hyb_Region.cvMean, ablationRes.Hyb_Fusion.cvMean] * 100;

b3 = bar([origAccs(:), hybAccs(:), hybCV(:)], 'grouped');
b3(1).FaceColor = [0.65 0.68 0.74];
b3(2).FaceColor = [0.13 0.45 0.78];
b3(3).FaceColor = [0.15 0.62 0.40];
set(gca, 'XTickLabel', {'Color ROI (21)', 'Texture GLCM (24)', 'Region Morph (12)', 'Hybrid Fusion (57)'}, ...
    'FontSize', 10, 'FontWeight', 'bold');
ylabel('Akurasi (%)', 'FontSize', 10.5, 'FontWeight', 'bold');
ylim([0 112]);
grid on;
title({'Studi Ablasi Kontribusi Enhancement dan Domain Fitur (Classifier: SVM ECOC RBF)', ' '}, ...
    'FontSize', 11.5, 'FontWeight', 'bold');
legend({'Test Acc - Original (Otsu)', 'Test Acc - Hybrid (Modul 1-4)', '5-Fold CV - Hybrid (Modul 1-4)'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'FontSize', 9.5);
for bi = 1:3
    xEnd = b3(bi).XEndPoints;
    yEnd = b3(bi).YEndPoints;
    for k = 1:numel(xEnd)
        text(xEnd(k), yEnd(k) + 1.2, sprintf('%.1f%%', yEnd(k)), ...
            'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontSize', 8.5, 'FontWeight', 'bold');
    end
end
exportgraphics(f3, fullfile(tmpOut, 'eas_fig3_ablation_study.png'), 'Resolution', 180);
close(f3);

% -------------------------------------------------------------------------
% Figure 4: Confusion Matrix Perbandingan 3 Classifier (SVM vs k-NN vs MLP)
% -------------------------------------------------------------------------
f4 = figure('Name', 'Fig 4: Confusion Matrix 3 Classifier', 'Color', 'w', ...
    'Position', [30 30 1380 460]);
t4 = tiledlayout(1, 3, 'Padding', 'loose', 'TileSpacing', 'compact');
title(t4, {'Confusion Matrix Pengujian (60 Citra Uji) - Pipeline Hybrid Terintegrasi', ' '}, ...
    'FontSize', 12, 'FontWeight', 'bold');

for mi = 1:3
    mk = modelKeys{mi};
    ev = easModel.modelEval.(mk);
    nexttile(mi);
    imagesc(ev.cmNorm, [0 1]);
    colormap(gca, parula);
    colorbar;
    set(gca, 'XTick', 1:nCats, 'XTickLabel', cats, 'YTick', 1:nCats, 'YTickLabel', cats, ...
        'FontSize', 9);
    xtickangle(30);
    xlabel('Predicted Class', 'FontWeight', 'bold');
    if mi == 1, ylabel('Actual Class', 'FontWeight', 'bold'); end
    title(sprintf('%s\nAcc=%.1f%% | F1=%.1f%% | Cost=%d', ...
        modelShort{mi}, 100*ev.accuracy, 100*ev.macroF1, ev.totalCost), ...
        'FontSize', 9.5, 'FontWeight', 'bold');
    for r = 1:nCats
        for c = 1:nCats
            valN = ev.cmNorm(r, c);
            valR = ev.cmRaw(r, c);
            txtClr = 'w';
            if valN > 0.55, txtClr = 'k'; end
            text(c, r, sprintf('%.2f\n(%d)', valN, valR), ...
                'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
                'FontSize', 8.5, 'FontWeight', 'bold', 'Color', txtClr);
        end
    end
end
exportgraphics(f4, fullfile(tmpOut, 'eas_fig4_confusion_matrices.png'), 'Resolution', 180);
close(f4);

% -------------------------------------------------------------------------
% Figure 5: Kurva ROC Multi-Kelas (One-vs-Rest) & Perbandingan Metrik 3 Model
% -------------------------------------------------------------------------
f5 = figure('Name', 'Fig 5: ROC Curve & Perbandingan Classifier', 'Color', 'w', ...
    'Position', [40 40 1320 530]);
t5 = tiledlayout(1, 2, 'Padding', 'loose', 'TileSpacing', 'loose');
title(t5, {'Evaluasi Performa Lanjut: Kurva ROC-AUC dan Perbandingan Metrik 3 Classifier', ' '}, ...
    'FontSize', 11.5, 'FontWeight', 'bold');

% Kiri: ROC One-vs-Rest Model Terbaik
nexttile(1);
hold on;
clrList = [0.12 0.46 0.71; 0.89 0.47 0.13; 0.17 0.63 0.17; 0.84 0.15 0.16; 0.58 0.40 0.74];
legStr = cell(1, nCats + 1);
for ci = 1:nCats
    rc = rocCurves.(bestKey){ci};
    plot(rc.fpr, rc.tpr, 'LineWidth', 2.0, 'Color', clrList(ci, :));
    legStr{ci} = sprintf('%s (AUC = %.3f)', cats{ci}, rc.auc);
end
plot([0 1], [0 1], '--k', 'LineWidth', 1.1);
legStr{nCats + 1} = 'Random Guess (AUC = 0.500)';
hold off;
xlim([0 1]); ylim([0 1.02]); grid on;
xlabel('False Positive Rate (FPR)', 'FontWeight', 'bold');
ylabel('True Positive Rate (TPR / Recall)', 'FontWeight', 'bold');
title(sprintf('Kurva ROC One-vs-Rest - %s (Macro AUC = %.3f)', bestEv.modelName, bestEv.macroAUC), ...
    'FontSize', 10, 'FontWeight', 'bold');
legend(legStr, 'Location', 'southeast', 'FontSize', 8.5);

% Kanan: Perbandingan Train, Test, 5-Fold CV, Macro-F1, Macro-AUC antar 3 model
nexttile(2);
compMat = zeros(3, 4);
for mi = 1:3
    ev = easModel.modelEval.(modelKeys{mi});
    compMat(mi, :) = [ev.accTrain, ev.accuracy, ev.cvMean, ev.macroF1] * 100;
end
b5 = bar(compMat, 'grouped');
b5(1).FaceColor = [0.55 0.62 0.72];
b5(2).FaceColor = [0.13 0.45 0.78];
b5(3).FaceColor = [0.15 0.62 0.40];
b5(4).FaceColor = [0.88 0.52 0.15];
set(gca, 'XTickLabel', modelShort, 'FontSize', 9.5, 'FontWeight', 'bold');
ylabel('Persentase (%)', 'FontWeight', 'bold');
ylim([0 115]); grid on;
title('Perbandingan Generalisasi 3 Model (Train vs Test vs CV vs F1)', 'FontSize', 10, 'FontWeight', 'bold');
legend({'Train Acc', 'Test Acc', '5-Fold CV', 'Macro F1'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'FontSize', 8.5);
for bi = 1:4
    xEnd = b5(bi).XEndPoints;
    yEnd = b5(bi).YEndPoints;
    for k = 1:numel(xEnd)
        text(xEnd(k), yEnd(k) + 1.0, sprintf('%.1f', yEnd(k)), ...
            'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontSize', 8, 'FontWeight', 'bold');
    end
end
exportgraphics(f5, fullfile(tmpOut, 'eas_fig5_roc_and_models.png'), 'Resolution', 180);
close(f5);

% -------------------------------------------------------------------------
% Figure 6: Prediksi 15 Citra Uji Berbeda (3/Kelas) menggunakan Model Terbaik
% -------------------------------------------------------------------------
f6 = figure('Name', 'Fig 6: Pengujian 15 Citra Uji', 'Color', 'w', ...
    'Position', [30 30 1350 860]);
t6 = tiledlayout(3, 5, 'Padding', 'loose', 'TileSpacing', 'loose');
sgTxt = sprintf('Pengujian 15 Citra Uji Baru (Non-Training) - Model Terbaik: %s (Akurasi %.1f%%)', ...
    bestEv.modelName, 100*bestEv.acc15);
title(t6, {sgTxt, ' '}, 'FontSize', 11.5, 'FontWeight', 'bold');

for k = 1:15
    nexttile;
    imShow = imread(test15Paths{k});
    imshow(imShow);
    trueL = test15True{k};
    predL = bestEv.pred15{k};
    conf  = 100 * max(bestEv.prob15(k, :));
    ok = strcmp(trueL, predL);
    clr = [0 0.55 0]; tag = 'BENAR';
    if ~ok, clr = [0.80 0 0]; tag = 'SALAH'; end
    title(sprintf('Uji %02d | True: %s', k, trueL), 'FontSize', 8.5, 'FontWeight', 'bold', 'Interpreter', 'none');
    xlabel(sprintf('Pred: %s (%.0f%%) [%s]', predL, conf, tag), ...
        'FontSize', 8, 'Color', clr, 'FontWeight', 'bold', 'Interpreter', 'none');
end
exportgraphics(f6, fullfile(tmpOut, 'eas_fig6_test15_predictions.png'), 'Resolution', 180);
close(f6);

% Salin semua PNG dari tempdir ke direktori kerja dan paketkan ZIP
pngFiles = {'eas_fig1_pipeline_5kelas.png', 'eas_fig2_stage12_metrics.png', ...
    'eas_fig3_ablation_study.png', 'eas_fig4_confusion_matrices.png', ...
    'eas_fig5_roc_and_models.png', 'eas_fig6_test15_predictions.png'};
for k = 1:numel(pngFiles)
    copyfile(fullfile(tmpOut, pngFiles{k}), pngFiles{k});
end

disp('RENDER_EAS_FIGURES_OK');
