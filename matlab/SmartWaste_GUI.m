function SmartWaste_GUI()
% =========================================================================
% APLIKASI GUI MATLAB: SMARTWASTE CLASSIFIER (EAS PENGOLAHAN CITRA DIGITAL)
% Kelompok : Surya Maulana Akhmad (240411100160)
%            Reno Syaelendra      (240411100020)
% Kelas    : Pengolahan Citra B | Universitas Trunojoyo Madura (2026)
% =========================================================================
% Mengintegrasikan seluruh tahapan Pengolahan Citra Digital secara visual:
%   1) Input Citra (Pop-up Menu Sampel Uji Cepat / Muat File Citra Bebas)
%   2) Radio Button Mode Pipeline (Hybrid Lengkap M1-M5 vs Original)
%   3) Pop-up Menu Pemilihan Model Classifier (SVM ECOC / k-NN / MLP)
%   4) Eksekusi Per-Tahap (Enhancement -> Segmentasi -> Fitur -> Klasifikasi)
%      maupun End-to-End 1 Klik + Grafik Probabilitas + Evaluasi CM & ROC
% Kompatibel 100% di MATLAB Online maupun MATLAB Desktop (tanpa .fig GUIDE)
% =========================================================================

% Muat model terlatih
modelFile = fullfile(pwd, 'smartwaste_eas_model.mat');
if ~exist(modelFile, 'file')
    modelFile = fullfile(fileparts(mfilename('fullpath')), 'smartwaste_eas_model.mat');
end
assert(exist(modelFile, 'file') == 2, ...
    'File smartwaste_eas_model.mat belum ditemukan! Jalankan smartwaste_train_evaluate terlebih dahulu.');
S = load(modelFile);
M = S.easModel;

% Cari folder dataset untuk sampel uji cepat
candDirs = {
    fullfile(pwd, 'smartwaste_dataset', 'dataset_original'), ...
    fullfile(fileparts(mfilename('fullpath')), 'smartwaste_dataset', 'dataset_original'), ...
    fullfile(fileparts(mfilename('fullpath')), '..', 'smartwaste_dataset', 'dataset_original'), ...
    fullfile(fileparts(pwd), 'smartwaste_dataset', 'dataset_original'), ...
    fullfile(pwd, 'dataset_original')
};
datasetDir = '';
for ci = 1:numel(candDirs)
    if exist(candDirs{ci}, 'dir')
        datasetDir = candDirs{ci};
        break;
    end
end

% State aplikasi
state = struct();
state.model     = M;
state.datasetDir= datasetDir;
state.Iorig     = [];
state.Ihyb      = [];
state.BW        = [];
state.Iroi      = [];
state.enhInfo   = [];
state.segInfo   = [];
state.featVec   = [];
state.featMeta  = [];
state.fileName  = '-';
state.trueLabel = '-';

% =========================================================================
% PEMBANGUNAN ANTARMUKA GRAFIS (FIGURE + PANEL + UICONTROL)
% =========================================================================
fig = figure('Name', 'SmartWaste Classifier GUI - EAS Pengolahan Citra Digital (Surya & Reno)', ...
    'NumberTitle', 'off', 'MenuBar', 'none', 'ToolBar', 'none', ...
    'Color', [0.95 0.96 0.98], 'Units', 'pixels', 'Position', [30 30 1140 610], ...
    'Resize', 'on');

% Header Banner
uicontrol(fig, 'Style', 'text', 'Units', 'normalized', 'Position', [0.01 0.935 0.98 0.055], ...
    'String', 'SMARTWASTE CLASSIFIER — Sistem Klasifikasi Citra Sampah Terintegrasi (Hybrid Modul 1-5) | Surya Maulana A. (24-160) & Reno Syaelendra (24-020)', ...
    'FontName', 'Segoe UI', 'FontSize', 11.5, 'FontWeight', 'bold', ...
    'BackgroundColor', [0.11 0.25 0.44], 'ForegroundColor', 'w', 'HorizontalAlignment', 'center');

% -------------------------------------------------------------------------
% PANEL KIRI: KONTROL INPUT, PIPELINE, CLASSIFIER, & TOMBOL PROSES
% -------------------------------------------------------------------------
pLeft = uipanel(fig, 'Title', 'Panel Kontrol & Pengaturan', 'FontSize', 10, 'FontWeight', 'bold', ...
    'BackgroundColor', [0.97 0.98 0.99], 'Units', 'normalized', 'Position', [0.01 0.02 0.23 0.90]);

% 1. Input Citra (Pop-up Menu Sampel Uji + Tombol Browse)
uicontrol(pLeft, 'Style', 'text', 'Units', 'normalized', 'Position', [0.05 0.92 0.90 0.045], ...
    'String', '1. Pilih Sampel Uji Cepat (15 Citra):', 'FontSize', 9, 'FontWeight', 'bold', ...
    'BackgroundColor', [0.97 0.98 0.99], 'HorizontalAlignment', 'left');

sampleItems = cell(1, numel(M.test15Names));
for k = 1:numel(M.test15Names)
    sampleItems{k} = sprintf('%02d. [%s] %s', k, upper(M.test15True{k}), M.test15Names{k});
end
hPopSample = uicontrol(pLeft, 'Style', 'popupmenu', 'Units', 'normalized', ...
    'Position', [0.05 0.87 0.90 0.05], 'String', sampleItems, 'FontSize', 8.5, ...
    'BackgroundColor', 'w', 'Callback', @onSelectSample);

uicontrol(pLeft, 'Style', 'pushbutton', 'Units', 'normalized', 'Position', [0.05 0.80 0.90 0.055], ...
    'String', 'Muat File Citra Lain (Browse)...', 'FontSize', 9, 'FontWeight', 'bold', ...
    'BackgroundColor', [0.20 0.52 0.82], 'ForegroundColor', 'w', 'Callback', @onBrowseImage);

% 2. Radio Button Group: Mode Pipeline (sesuai tutorial Pertemuan 15!)
bgMode = uibuttongroup(pLeft, 'Title', '2. Mode Pipeline (Radio Button)', 'FontSize', 9, ...
    'FontWeight', 'bold', 'BackgroundColor', [0.97 0.98 0.99], ...
    'Units', 'normalized', 'Position', [0.05 0.65 0.90 0.13]);
hRbHybrid = uicontrol(bgMode, 'Style', 'radiobutton', 'Units', 'normalized', ...
    'Position', [0.06 0.55 0.90 0.38], 'String', 'Hybrid Lengkap (Modul 1-5)', ...
    'FontSize', 8.5, 'Value', 1, 'BackgroundColor', [0.97 0.98 0.99]);
hRbOrig = uicontrol(bgMode, 'Style', 'radiobutton', 'Units', 'normalized', ...
    'Position', [0.06 0.12 0.90 0.38], 'String', 'Original (Tanpa Enhancement)', ...
    'FontSize', 8.5, 'Value', 0, 'BackgroundColor', [0.97 0.98 0.99]);

% 3. Pop-up Menu: Pilih Algoritma Classifier (sesuai tutorial Pertemuan 15!)
uicontrol(pLeft, 'Style', 'text', 'Units', 'normalized', 'Position', [0.05 0.59 0.90 0.045], ...
    'String', '3. Algoritma Classifier (Pop-up):', 'FontSize', 9, 'FontWeight', 'bold', ...
    'BackgroundColor', [0.97 0.98 0.99], 'HorizontalAlignment', 'left');
hPopModel = uicontrol(pLeft, 'Style', 'popupmenu', 'Units', 'normalized', ...
    'Position', [0.05 0.54 0.90 0.05], 'FontSize', 9, 'BackgroundColor', 'w', ...
    'String', {'SVM (ECOC RBF)', 'K-Nearest Neighbor (k-NN)', 'Neural Network (MLP)'});

% 4. Tombol Eksekusi Per-Tahap & End-to-End
uicontrol(pLeft, 'Style', 'text', 'Units', 'normalized', 'Position', [0.05 0.48 0.90 0.04], ...
    'String', '4. Tahapan Pengolahan Citra:', 'FontSize', 9, 'FontWeight', 'bold', ...
    'BackgroundColor', [0.97 0.98 0.99], 'HorizontalAlignment', 'left');

uicontrol(pLeft, 'Style', 'pushbutton', 'Units', 'normalized', 'Position', [0.05 0.415 0.90 0.055], ...
    'String', 'Tahap 1: Image Enhancement (M1-2)', 'FontSize', 8.5, ...
    'BackgroundColor', [0.92 0.95 0.99], 'Callback', @onStep1Enhance);

uicontrol(pLeft, 'Style', 'pushbutton', 'Units', 'normalized', 'Position', [0.05 0.35 0.90 0.055], ...
    'String', 'Tahap 2: Segmentasi & Morfologi (M3-4)', 'FontSize', 8.5, ...
    'BackgroundColor', [0.92 0.95 0.99], 'Callback', @onStep2Segment);

uicontrol(pLeft, 'Style', 'pushbutton', 'Units', 'normalized', 'Position', [0.05 0.285 0.90 0.055], ...
    'String', 'Tahap 3: Ekstraksi Fitur ROI (M4)', 'FontSize', 8.5, ...
    'BackgroundColor', [0.92 0.95 0.99], 'Callback', @onStep3Extract);

uicontrol(pLeft, 'Style', 'pushbutton', 'Units', 'normalized', 'Position', [0.05 0.22 0.90 0.055], ...
    'String', 'Tahap 4: Klasifikasi & Prediksi (M5)', 'FontSize', 8.5, ...
    'BackgroundColor', [0.92 0.95 0.99], 'Callback', @onStep4Classify);

uicontrol(pLeft, 'Style', 'pushbutton', 'Units', 'normalized', 'Position', [0.05 0.14 0.90 0.065], ...
    'String', 'JALANKAN SEMUA (END-TO-END)', 'FontSize', 9.5, 'FontWeight', 'bold', ...
    'BackgroundColor', [0.12 0.56 0.34], 'ForegroundColor', 'w', 'Callback', @onRunAll);

uicontrol(pLeft, 'Style', 'pushbutton', 'Units', 'normalized', 'Position', [0.05 0.075 0.90 0.052], ...
    'String', 'Lihat Evaluasi Model (CM & ROC)', 'FontSize', 8.5, 'FontWeight', 'bold', ...
    'BackgroundColor', [0.88 0.54 0.14], 'ForegroundColor', 'w', 'Callback', @onShowEval);

uicontrol(pLeft, 'Style', 'pushbutton', 'Units', 'normalized', 'Position', [0.05 0.015 0.90 0.048], ...
    'String', 'Reset Tampilan', 'FontSize', 8.5, 'BackgroundColor', [0.88 0.89 0.91], ...
    'Callback', @onReset);

% -------------------------------------------------------------------------
% PANEL TENGAH: VISUALISASI 4 TAHAP PENGOLAHAN CITRA (GRID 2x2)
% -------------------------------------------------------------------------
pMid = uipanel(fig, 'Title', 'Visualisasi Tahapan Pengolahan Citra (Input -> Enhancement -> Segmentasi -> ROI & Skeleton)', ...
    'FontSize', 10, 'FontWeight', 'bold', 'BackgroundColor', 'w', ...
    'Units', 'normalized', 'Position', [0.25 0.02 0.49 0.90]);

ax1 = axes('Parent', pMid, 'Units', 'normalized', 'Position', [0.04 0.52 0.43 0.40]);
ax2 = axes('Parent', pMid, 'Units', 'normalized', 'Position', [0.53 0.52 0.43 0.40]);
ax3 = axes('Parent', pMid, 'Units', 'normalized', 'Position', [0.04 0.04 0.43 0.40]);
ax4 = axes('Parent', pMid, 'Units', 'normalized', 'Position', [0.53 0.04 0.43 0.40]);
hideAxToolbar([ax1, ax2, ax3, ax4]);
clearAxes(ax1, '1. Citra Input Asli');
clearAxes(ax2, '2. Enhancement Hybrid (M1-M2)');
clearAxes(ax3, '3. Mask Segmentasi + Morfologi');
clearAxes(ax4, '4. Overlay ROI, Boundary & Skel');

% -------------------------------------------------------------------------
% PANEL KANAN: HASIL KLASIFIKASI, PROBABILITAS, & LOG FITUR TERUKUR
% -------------------------------------------------------------------------
pRight = uipanel(fig, 'Title', 'Hasil Klasifikasi & Analisis Fitur', 'FontSize', 10, ...
    'FontWeight', 'bold', 'BackgroundColor', [0.97 0.98 0.99], ...
    'Units', 'normalized', 'Position', [0.75 0.02 0.24 0.90]);

hPredBox = uicontrol(pRight, 'Style', 'text', 'Units', 'normalized', ...
    'Position', [0.05 0.81 0.90 0.16], 'FontSize', 9.5, 'FontWeight', 'bold', ...
    'BackgroundColor', [0.90 0.94 0.99], 'ForegroundColor', [0.08 0.22 0.40], ...
    'HorizontalAlignment', 'center', ...
    'String', sprintf('MENUNGGU CITRA\nPilih sampel atau klik\nJALANKAN SEMUA'));

axProb = axes('Parent', pRight, 'Units', 'normalized', 'Position', [0.17 0.47 0.77 0.29]);
hideAxToolbar(axProb);
title(axProb, 'Probabilitas Kelas (%)', 'FontSize', 9, 'FontWeight', 'bold');
ylim(axProb, [0 100]); grid(axProb, 'on');

uicontrol(pRight, 'Style', 'text', 'Units', 'normalized', 'Position', [0.05 0.345 0.90 0.04], ...
    'String', 'Ringkasan Metrik & Fitur Terukur:', 'FontSize', 9, 'FontWeight', 'bold', ...
    'BackgroundColor', [0.97 0.98 0.99], 'HorizontalAlignment', 'left');

hLogBox = uicontrol(pRight, 'Style', 'edit', 'Max', 20, 'Min', 1, 'Enable', 'inactive', ...
    'Units', 'normalized', 'Position', [0.05 0.02 0.90 0.32], ...
    'FontName', 'Consolas', 'FontSize', 8, 'HorizontalAlignment', 'left', ...
    'BackgroundColor', 'w', 'String', {'Status: Siap.', 'Pilih sampel uji lalu klik', 'JALANKAN SEMUA (END-TO-END).'});

% Muat otomatis sampel organik (indeks 10) sebagai tampilan awal representatif
defaultIdx = min(10, numel(M.test15Names));
set(hPopSample, 'Value', defaultIdx);
loadSampleByIndex(defaultIdx);
onRunAll();

% =========================================================================
% CALLBACK FUNCTIONS
% =========================================================================
    function hideAxToolbar(axList)
        for kAx = 1:numel(axList)
            try
                axList(kAx).Toolbar.Visible = 'off';
            catch
            end
        end
    end

    function clearAxes(ax, ttl)
        cla(ax); axis(ax, 'off');
        hideAxToolbar(ax);
        title(ax, ttl, 'FontSize', 9, 'FontWeight', 'bold');
    end

    function loadSampleByIndex(idx)
        relP = M.test15RelPaths{idx};
        fullP = fullfile(state.datasetDir, relP);
        if exist(fullP, 'file')
            state.Iorig     = imread(fullP);
            state.fileName  = M.test15Names{idx};
            state.trueLabel = M.test15True{idx};
            state.Ihyb = []; state.BW = []; state.featVec = [];
            axes(ax1); imshow(state.Iorig); hideAxToolbar(ax1);
            title(ax1, sprintf('1. Input: %s (True: %s)', state.fileName, state.trueLabel), ...
                'FontSize', 8.5, 'FontWeight', 'bold', 'Interpreter', 'none');
            clearAxes(ax2, '2. Hasil Enhancement Hybrid (M1-M2)');
            clearAxes(ax3, '3. Mask Segmentasi + Morfologi (M3-M4)');
            clearAxes(ax4, '4. Overlay ROI, Boundary & Skeleton');
            set(hLogBox, 'String', {['Citra dimuat: ' state.fileName], ...
                ['Resolusi: ' sprintf('%dx%dx%d', size(state.Iorig,1), size(state.Iorig,2), size(state.Iorig,3))], ...
                ['Label Aktual: ' state.trueLabel], 'Klik Tahap 1-4 atau JALANKAN SEMUA.'});
        end
    end

    function onSelectSample(~, ~)
        idx = get(hPopSample, 'Value');
        loadSampleByIndex(idx);
    end

    function onBrowseImage(~, ~)
        [fn, pn] = uigetfile({'*.jpg;*.jpeg;*.png;*.bmp', 'File Citra (*.jpg, *.png, *.bmp)'}, ...
            'Pilih Citra Sampah untuk Klasifikasi');
        if isequal(fn, 0), return; end
        state.Iorig     = imread(fullfile(pn, fn));
        state.fileName  = fn;
        state.trueLabel = 'Tidak Diketahui (Uji Bebas)';
        state.Ihyb = []; state.BW = []; state.featVec = [];
        axes(ax1); imshow(state.Iorig);
        title(ax1, sprintf('1. Input: %s', fn), 'FontSize', 9, 'FontWeight', 'bold', 'Interpreter', 'none');
        clearAxes(ax2, '2. Hasil Enhancement Hybrid (M1-M2)');
        clearAxes(ax3, '3. Mask Segmentasi + Morfologi (M3-M4)');
        clearAxes(ax4, '4. Overlay ROI, Boundary & Skeleton');
    end

    function onStep1Enhance(~, ~)
        if isempty(state.Iorig), return; end
        useHybrid = (get(hRbHybrid, 'Value') == 1);
        if useHybrid
            [state.Ihyb, state.enhInfo] = smartwaste_enhance_hybrid(state.Iorig);
            axes(ax2); imshow(state.Ihyb); hideAxToolbar(ax2);
            title(ax2, sprintf('2. Hybrid Enh (E: %.2f->%.2f | G: %.0f->%.0f)', ...
                state.enhInfo.entOrig, state.enhInfo.entHyb, ...
                state.enhInfo.gradOrig, state.enhInfo.gradHyb), 'FontSize', 8.5, 'FontWeight', 'bold');
        else
            state.Ihyb = state.Iorig;
            [~, state.enhInfo] = smartwaste_enhance_hybrid(state.Iorig);
            axes(ax2); imshow(state.Iorig); hideAxToolbar(ax2);
            title(ax2, '2. Mode Original (Tanpa Enhancement)', 'FontSize', 8.5, 'FontWeight', 'bold');
        end
    end

    function onStep2Segment(~, ~)
        if isempty(state.Iorig), return; end
        if isempty(state.Ihyb), onStep1Enhance(); end
        useHybrid = (get(hRbHybrid, 'Value') == 1);
        segMode = 'hybrid';
        if ~useHybrid, segMode = 'otsu'; end
        [state.BW, state.Iroi, state.segInfo] = smartwaste_segment_hybrid(state.Ihyb, segMode);
        axes(ax3); imshow(state.BW); hideAxToolbar(ax3);
        title(ax3, sprintf('3. Mask %s (Area %.1f%%, CC=%d)', ...
            upper(segMode), state.segInfo.areaPct, state.segInfo.numCompClean), ...
            'FontSize', 8.5, 'FontWeight', 'bold');
        axes(ax4); imshow(state.segInfo.I_overlay); hideAxToolbar(ax4);
        title(ax4, sprintf('4. ROI + Boundary & Skel (dE=%.1f)', ...
            state.segInfo.deltaE), 'FontSize', 8.5, 'FontWeight', 'bold');
    end

    function onStep3Extract(~, ~)
        if isempty(state.BW), onStep2Segment(); end
        [state.featVec, ~, state.featMeta] = smartwaste_extract_features(state.Ihyb, state.BW, state.segInfo);
        fm = state.featMeta;
        lines = {
            sprintf('File    : %s', state.fileName)
            sprintf('Fitur   : %d dim (Col=%d, Tex=%d, Reg=%d)', fm.nTotal, fm.nColor, fm.nTexture, fm.nRegion)
            sprintf('Lab Mean: L=%.1f, a=%.1f, b=%.1f', fm.labMean(1), fm.labMean(2), fm.labMean(3))
            sprintf('GLCM    : Con=%.3f, Cor=%.3f', fm.glcmMean(1), fm.glcmMean(2))
            sprintf('          Ene=%.3f, Hom=%.3f', fm.glcmMean(3), fm.glcmMean(4))
            sprintf('Region  : Area=%.1f%%, Sol=%.3f', fm.areaPct, fm.solidity)
            sprintf('          Circ=%.3f, Ecc=%.3f', fm.circularity, fm.eccentricity)
            sprintf('Morph   : Skel=%d px, EndPts=%d', fm.skelPx, fm.endPts)
        };
        set(hLogBox, 'String', lines);
    end

    function onStep4Classify(~, ~)
        if isempty(state.featVec), onStep3Extract(); end
        useHybrid = (get(hRbHybrid, 'Value') == 1);
        mIdx = get(hPopModel, 'Value');
        mKeys = {'SVM', 'KNN', 'MLP'};
        mk = mKeys{mIdx};

        if useHybrid
            mdl = M.hybridModels.(mk);
            pipeTxt = 'Hybrid';
        else
            mdl = M.originalModels.(mk);
            pipeTxt = 'Original';
        end

        [predCat, rawSc] = predict(mdl, state.featVec);
        if isa(mdl, 'ClassificationECOC')
            try
                [~, ~, ~, post] = predict(mdl, state.featVec);
                probs = post;
            catch
                s0 = rawSc - max(rawSc); probs = exp(s0) / sum(exp(s0));
            end
        else
            if all(rawSc >= 0) && abs(sum(rawSc) - 1) < 1e-2
                probs = rawSc;
            else
                s0 = rawSc - max(rawSc); probs = exp(s0) / sum(exp(s0));
            end
        end
        predLbl = char(predCat);
        [maxP, ~] = max(probs);

        % Rekomendasi tempat sampah sesuai jenis material
        binMap = containers.Map( ...
            {'organik', 'plastik', 'kertas', 'logam', 'kaca'}, ...
            {'Tong HIJAU (Kompos Organik)', 'Tong KUNING (Daur Ulang Plastik)', ...
             'Tong BIRU (Daur Ulang Kertas)', 'Tong ABU-ABU (Daur Ulang Logam)', ...
             'Tong MERAH/KHUSUS (Kaca / Hati-hati)'});
        binRec = binMap(predLbl);

        % Warna status prediksi
        if strcmpi(state.trueLabel, predLbl)
            boxBg = [0.86 0.96 0.89]; boxFg = [0.05 0.42 0.16]; statusTag = '[BENAR]';
        elseif contains(state.trueLabel, 'Uji Bebas')
            boxBg = [0.88 0.94 0.99]; boxFg = [0.08 0.25 0.48]; statusTag = '[PREDIKSI]';
        else
            boxBg = [0.99 0.89 0.89]; boxFg = [0.65 0.08 0.08]; statusTag = ['[Actual: ' state.trueLabel ']'];
        end

        set(hPredBox, 'BackgroundColor', boxBg, 'ForegroundColor', boxFg, ...
            'String', sprintf('PREDIKSI: %s %s\nKeyakinan: %.1f%% (%s | %s)\n%s', ...
            upper(predLbl), statusTag, 100*maxP, mk, pipeTxt, binRec));

        % Plot grafik bar probabilitas 5 kelas
        axes(axProb);
        bP = bar(100 * probs(:), 'FaceColor', 'flat');
        hideAxToolbar(axProb);
        for ci = 1:numel(M.categories)
            if strcmp(M.categories{ci}, predLbl)
                bP.CData(ci, :) = [0.12 0.56 0.34];
            else
                bP.CData(ci, :) = [0.55 0.68 0.82];
            end
        end
        set(axProb, 'XTick', 1:numel(M.categories), 'XTickLabel', M.categories, 'FontSize', 8);
        xtickangle(25);
        ylim(axProb, [0 108]); ylabel(axProb, 'Prob (%)', 'FontSize', 8);
        title(axProb, sprintf('Skor Keyakinan %s (%%)', mk), 'FontSize', 9, 'FontWeight', 'bold');
        grid(axProb, 'on');
        for ci = 1:numel(probs)
            text(axProb, ci, 100*probs(ci) + 2, sprintf('%.0f%%', 100*probs(ci)), ...
                'HorizontalAlignment', 'center', 'FontSize', 7.5, 'FontWeight', 'bold');
        end
    end

    function onRunAll(~, ~)
        onStep1Enhance();
        onStep2Segment();
        onStep3Extract();
        onStep4Classify();
    end

    function onShowEval(~, ~)
        mIdx = get(hPopModel, 'Value');
        mKeys = {'SVM', 'KNN', 'MLP'};
        mk = mKeys{mIdx};
        ev = M.modelEval.(mk);
        fEv = figure('Name', sprintf('Evaluasi Performa Model %s', ev.modelName), ...
            'Color', 'w', 'Position', [100 100 1020 430]);
        tEv = tiledlayout(1, 2, 'Padding', 'loose', 'TileSpacing', 'loose');
        title(tEv, sprintf('Evaluasi Performa %s | Test Acc=%.1f%% | 5-Fold CV=%.1f%% | Macro-F1=%.1f%% | Cost=%d', ...
            ev.modelName, 100*ev.accuracy, 100*ev.cvMean, 100*ev.macroF1, ev.totalCost), ...
            'FontSize', 10.5, 'FontWeight', 'bold');

        nexttile(1);
        imagesc(ev.cmNorm, [0 1]); colormap(gca, parula); colorbar;
        set(gca, 'XTick', 1:numel(M.categories), 'XTickLabel', M.categories, ...
                 'YTick', 1:numel(M.categories), 'YTickLabel', M.categories, 'FontSize', 9);
        xtickangle(25); xlabel('Predicted'); ylabel('Actual');
        title('Confusion Matrix (60 Citra Uji)', 'FontWeight', 'bold');
        for r = 1:numel(M.categories)
            for c = 1:numel(M.categories)
                tc = 'w'; if ev.cmNorm(r,c) > 0.55, tc = 'k'; end
                text(c, r, sprintf('%.2f (%d)', ev.cmNorm(r,c), ev.cmRaw(r,c)), ...
                    'HorizontalAlignment', 'center', 'FontSize', 8, 'FontWeight', 'bold', 'Color', tc);
            end
        end

        nexttile(2);
        hold on;
        for ci = 1:numel(M.categories)
            rc = ev.roc{ci};
            plot(rc.fpr, rc.tpr, 'LineWidth', 1.8);
        end
        plot([0 1], [0 1], '--k');
        hold off; grid on; xlim([0 1]); ylim([0 1.02]);
        xlabel('False Positive Rate'); ylabel('True Positive Rate');
        title(sprintf('Kurva ROC One-vs-Rest (Macro AUC = %.3f)', ev.macroAUC), 'FontWeight', 'bold');
        lg = cell(1, numel(M.categories));
        for ci = 1:numel(M.categories)
            lg{ci} = sprintf('%s (AUC=%.2f)', M.categories{ci}, ev.perClassAUC(ci));
        end
        legend(lg, 'Location', 'southeast');
    end

    function onReset(~, ~)
        state.Ihyb = []; state.BW = []; state.featVec = [];
        clearAxes(ax2, '2. Hasil Enhancement Hybrid (M1-M2)');
        clearAxes(ax3, '3. Mask Segmentasi + Morfologi (M3-M4)');
        clearAxes(ax4, '4. Overlay ROI, Boundary & Skeleton');
        cla(axProb);
        set(hPredBox, 'BackgroundColor', [0.90 0.94 0.99], 'ForegroundColor', [0.08 0.22 0.40], ...
            'String', sprintf('Tampilan di-reset.\nKlik JALANKAN SEMUA.'));
    end
end
