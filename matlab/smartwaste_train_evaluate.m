% =========================================================================
% TAHAP 4: TRAINING, EVALUASI PERFORMA LENGKAP, & EKSPOR MODEL EAS
% Proyek Akhir EAS : SmartWaste Classifier (Integrasi Hybrid Modul 1 - 5)
% Kelompok         : Surya Maulana Akhmad (240411100160)
%                    Reno Syaelendra      (240411100020)
% Kelas            : Pengolahan Citra B | Dosen: Fifin Ayu Mufarroha, S.Kom., M.Kom.
% =========================================================================
clearvars -except SKIP_PLOTS;
close all; clc;
rng(160, 'twister');

if exist('eas_log.txt', 'file'), delete('eas_log.txt'); end
diary('eas_log.txt');

fprintf('=======================================================================\n');
fprintf('  EVALUASI AKHIR SEMESTER (EAS) - PENGOLAHAN CITRA DIGITAL\n');
fprintf('  SMARTWASTE CLASSIFIER: SISTEM KLASIFIKASI CITRA SAMPAH TERINTEGRASI\n');
fprintf('  Kelompok: Surya Maulana Akhmad (240411100160)\n');
fprintf('            Reno Syaelendra      (240411100020)\n');
fprintf('=======================================================================\n\n');

% Cari direktori dataset original (di folder kerja atau subfolder)
candDirs = {
    fullfile(pwd, 'smartwaste_dataset', 'dataset_original'), ...
    fullfile(pwd, 'dataset_original'), ...
    fullfile(fileparts(pwd), 'smartwaste_dataset', 'dataset_original')
};
origDir = '';
for ci = 1:numel(candDirs)
    if exist(candDirs{ci}, 'dir')
        origDir = candDirs{ci};
        break;
    end
end
assert(~isempty(origDir), 'Folder smartwaste_dataset/dataset_original tidak ditemukan!');

imdsOrig = imageDatastore(origDir, 'LabelSource', 'foldernames', 'IncludeSubfolders', true);
cats = categories(imdsOrig.Labels);
nCats = numel(cats);
nFiles = numel(imdsOrig.Files);
yAll = categorical(imdsOrig.Labels, cats);

fprintf('[1. DATASET PROYEK AKHIR]\n');
fprintf('  Direktori    : %s\n', origDir);
fprintf('  Total Citra  : %d citra (%d kelas)\n', nFiles, nCats);
disp(countEachLabel(imdsOrig));

% =========================================================================
% 2. EKSEKUSI PIPELINE TERINTEGRASI (TAHAP 1 -> TAHAP 2 -> TAHAP 3)
%    Untuk 2 mode perbandingan ablasi:
%    - Mode Original (Tanpa Enhancement Tahap 1 -> Segmentasi -> Fitur ROI)
%    - Mode Hybrid   (Enhancement Tahap 1 -> Segmentasi -> Fitur ROI)
% =========================================================================
fprintf('\n[2. EKSEKUSI PIPELINE END-TO-END PADA %d CITRA]\n', nFiles);
tStart = tic;

X_orig_all = zeros(nFiles, 57);
X_hyb_all  = zeros(nFiles, 57);

% Catat metrik kuantitatif Tahap 1 (Enhancement) dan Tahap 2 (Segmentation)
enhEntOrig = zeros(nFiles, 1); enhEntHyb = zeros(nFiles, 1);
enhStdOrig = zeros(nFiles, 1); enhStdHyb = zeros(nFiles, 1);
enhGrdOrig = zeros(nFiles, 1); enhGrdHyb = zeros(nFiles, 1);

segAreaHyb  = zeros(nFiles, 1); segAreaOtsu  = zeros(nFiles, 1);
segDeHyb    = zeros(nFiles, 1); segEdgeHyb   = zeros(nFiles, 1);
segCcRaw    = zeros(nFiles, 1); segCcOtsu    = zeros(nFiles, 1);
segCcClean  = zeros(nFiles, 1); segSkelPx    = zeros(nFiles, 1);
segEndPts   = zeros(nFiles, 1);

% Simpan 1 contoh visual lengkap per kelas untuk dokumentasi & laporan
sampleVis = cell(1, nCats);
sampleCaptured = false(1, nCats);

for i = 1:nFiles
    Iorig = imread(imdsOrig.Files{i});
    if size(Iorig, 3) == 1
        Iorig = cat(3, Iorig, Iorig, Iorig);
    end
    clsIdx = find(strcmp(cats, char(yAll(i))), 1);

    % --- A. Pipeline Original (Tanpa Enhancement -> Segmentasi Otsu/Hybrid -> Fitur) ---
    [BW_o, ~, segInfo_o] = smartwaste_segment_hybrid(Iorig, 'otsu');
    [fv_o, ~, ~] = smartwaste_extract_features(Iorig, BW_o, segInfo_o);
    X_orig_all(i, :) = fv_o;

    % --- B. Pipeline Hybrid Terintegrasi (Modul 1-2 -> Modul 3-4 -> Modul 4-5) ---
    [Ihyb, enhInfo] = smartwaste_enhance_hybrid(Iorig);
    [BW_h, Iroi_h, segInfo_h] = smartwaste_segment_hybrid(Ihyb, 'hybrid');
    [fv_h, ~, featMeta_h] = smartwaste_extract_features(Ihyb, BW_h, segInfo_h);
    X_hyb_all(i, :) = fv_h;

    % Rekam statistik Tahap 1 & Tahap 2
    enhEntOrig(i) = enhInfo.entOrig; enhEntHyb(i) = enhInfo.entHyb;
    enhStdOrig(i) = enhInfo.stdOrig; enhStdHyb(i) = enhInfo.stdHyb;
    enhGrdOrig(i) = enhInfo.gradOrig; enhGrdHyb(i) = enhInfo.gradHyb;

    segAreaHyb(i) = segInfo_h.areaPct;
    segAreaOtsu(i)= segInfo_h.areaPctOtsu;
    segDeHyb(i)   = segInfo_h.deltaE;
    segEdgeHyb(i) = segInfo_h.edgeAlignPct;
    segCcRaw(i)   = segInfo_h.numCompRaw;
    segCcOtsu(i)  = segInfo_h.numCompOtsu;
    segCcClean(i) = segInfo_h.numCompClean;
    segSkelPx(i)  = segInfo_h.skelPx;
    segEndPts(i)  = segInfo_h.endPts;

    if ~sampleCaptured(clsIdx)
        [~, fname, ext] = fileparts(imdsOrig.Files{i});
        sv = struct();
        sv.className = cats{clsIdx};
        sv.fileName  = [fname ext];
        sv.Iorig     = Iorig;
        sv.Ihyb      = Ihyb;
        sv.BW_otsu   = segInfo_h.BW_otsu;
        sv.BW_clean  = BW_h;
        sv.Iroi      = Iroi_h;
        sv.Ioverlay  = segInfo_h.I_overlay;
        sv.enhInfo   = struct('entOrig', enhInfo.entOrig, 'entHyb', enhInfo.entHyb, ...
                              'stdOrig', enhInfo.stdOrig, 'stdHyb', enhInfo.stdHyb, ...
                              'gradOrig', enhInfo.gradOrig, 'gradHyb', enhInfo.gradHyb);
        sv.segInfo   = struct('areaPct', segInfo_h.areaPct, 'deltaE', segInfo_h.deltaE, ...
                              'edgeAlignPct', segInfo_h.edgeAlignPct, 'numCompOtsu', segInfo_h.numCompOtsu, ...
                              'numCompClean', segInfo_h.numCompClean, 'skelPx', segInfo_h.skelPx, ...
                              'endPts', segInfo_h.endPts);
        sv.featMeta  = featMeta_h;
        sampleVis{clsIdx} = sv;
        sampleCaptured(clsIdx) = true;
    end

    if mod(i, 40) == 0 || i == nFiles
        fprintf('  Progres ekstraksi pipeline: %3d / %d citra (%.1f detik)\n', i, nFiles, toc(tStart));
    end
end

% Uji tambahan Restorasi Noise Campuran (Modul 2) pada 5 sampel kelas
fprintf('\n[2b. VERIFIKASI RESTORASI NOISE CAMPURAN (MODUL 2)]\n');
rng(160, 'twister');
mseNoisy = zeros(1, nCats); psnrNoisy = zeros(1, nCats); ssimNoisy = zeros(1, nCats);
mseRest  = zeros(1, nCats); psnrRest  = zeros(1, nCats); ssimRest  = zeros(1, nCats);
for ci = 1:nCats
    refG = rgb2gray(sampleVis{ci}.Iorig);
    noisyRgb = imnoise(imnoise(sampleVis{ci}.Iorig, 'gaussian', 0, 0.005), 'salt & pepper', 0.05);
    noisyG = rgb2gray(noisyRgb);
    % Restorasi Tahap 1 tanpa CLAHE/Sharpen agar metrik fidelitas MSE/PSNR/SSIM akurat
    restRgb = noisyRgb;
    for ch = 1:3
        restRgb(:,:,ch) = medfilt2(noisyRgb(:,:,ch), [3 3], 'symmetric');
    end
    restLab = rgb2lab(restRgb);
    restLab(:,:,1) = min(max(wiener2(restLab(:,:,1)/100, [3 3]), 0), 1) * 100;
    restG = rgb2gray(im2uint8(lab2rgb(restLab, 'OutputType', 'double')));

    mseNoisy(ci)  = mean((double(refG(:)) - double(noisyG(:))).^2);
    psnrNoisy(ci) = 10 * log10(255^2 / max(mseNoisy(ci), eps));
    ssimNoisy(ci) = ssim(noisyG, refG);
    mseRest(ci)   = mean((double(refG(:)) - double(restG(:))).^2);
    psnrRest(ci)  = 10 * log10(255^2 / max(mseRest(ci), eps));
    ssimRest(ci)  = ssim(restG, refG);
    fprintf('  %-8s | Noisy: PSNR=%5.2f dB, SSIM=%.4f -> Restored: PSNR=%5.2f dB, SSIM=%.4f\n', ...
        cats{ci}, psnrNoisy(ci), ssimNoisy(ci), psnrRest(ci), ssimRest(ci));
end

fprintf('\n[RINGKASAN KUANTITATIF TAHAP 1 & TAHAP 2 (200 CITRA)]\n');
fprintf('  Tahap 1 (Enhancement) : Entropy %.4f -> %.4f | Std %.2f -> %.2f | Gradient %.2f -> %.2f\n', ...
    mean(enhEntOrig), mean(enhEntHyb), mean(enhStdOrig), mean(enhStdHyb), mean(enhGrdOrig), mean(enhGrdHyb));
fprintf('  Tahap 2 (Segmentasi)  : Area=%.2f%% | DeltaE=%.2f | EdgeAlign=%.2f%% | Comp Otsu=%.1f -> Clean=%.1f\n', ...
    mean(segAreaHyb), mean(segDeHyb), mean(segEdgeHyb), mean(segCcOtsu), mean(segCcClean));

% =========================================================================
% 3. PEMBAGIAN DATA STRATIFIED HOLD-OUT 70:30 (140 TRAIN / 60 TEST)
% =========================================================================
rng(160, 'twister');
trainIdx = [];
testIdx  = [];
test15Idx = [];
for ci = 1:nCats
    idxC = find(yAll == cats{ci});
    perm = idxC(randperm(numel(idxC)));
    nTr  = round(0.70 * numel(perm)); % 28 train, 12 test
    trainIdx  = [trainIdx; perm(1:nTr)]; %#ok<AGROW>
    testIdx   = [testIdx;  perm(nTr+1:end)]; %#ok<AGROW>
    test15Idx = [test15Idx; perm(nTr+1 : nTr+3)]; %#ok<AGROW> % 3 citra uji/kelas = 15 citra
end

yTrain = yAll(trainIdx);
yTest  = yAll(testIdx);
fprintf('\n[3. PEMBAGIAN DATASET STRATIFIED]\n');
fprintf('  Training Set (70%%) : %d citra (28/kelas)\n', numel(trainIdx));
fprintf('  Testing Set  (30%%) : %d citra (12/kelas)\n', numel(testIdx));
fprintf('  Sampel Uji Khusus  : %d citra (3/kelas, tidak masuk training)\n', numel(test15Idx));

% Cost Matrix 5x5 khusus pemilahan sampah SmartWaste (baris=Actual, kolom=Predicted)
% Urutan kelas: [kaca, kertas, logam, organik, plastik]
% Kesalahan fatal: kaca/logam diprediksi organik (kontaminasi kompos & bahaya = 10)
% Kesalahan tinggi: plastik diprediksi organik (mikroplastik kompos = 6)
% Kesalahan sedang: organik diprediksi anorganik (kontaminasi daur ulang = 4)
% Kesalahan ringan: tertukar antar anorganik (biaya sortir ulang = 2)
costMatrix = [
    0,  2,  2, 10,  2;  % Actual kaca
    2,  0,  2,  3,  2;  % Actual kertas
    2,  2,  0, 10,  2;  % Actual logam
    4,  4,  4,  0,  4;  % Actual organik
    2,  2,  2,  6,  0   % Actual plastik
];

% =========================================================================
% 4. STUDI ABLASI KONTRIBUSI SETIAP TAHAP (ENHANCEMENT & DOMAIN FITUR)
%    Indeks kolom: Color=1:21, Texture=22:45, Region=46:57, Fusion=1:57
% =========================================================================
fprintf('\n[4. STUDI ABLASI: KONTRIBUSI ENHANCEMENT & SETIAP DOMAIN FITUR (SVM RBF)]\n');
ablationConfigs = {
    'Orig_Color',   'Original (Otsu)', 'Color (21)',          X_orig_all(:, 1:21);
    'Orig_Texture', 'Original (Otsu)', 'Texture GLCM (24)',   X_orig_all(:, 22:45);
    'Orig_Region',  'Original (Otsu)', 'Region Morph (12)',   X_orig_all(:, 46:57);
    'Orig_Fusion',  'Original (Otsu)', 'Fusion All (57)',     X_orig_all(:, 1:57);
    'Hyb_Color',    'Hybrid (M1-M4)',  'Color ROI (21)',      X_hyb_all(:, 1:21);
    'Hyb_Texture',  'Hybrid (M1-M4)',  'Texture GLCM (24)',   X_hyb_all(:, 22:45);
    'Hyb_Region',   'Hybrid (M1-M4)',  'Region Morph (12)',   X_hyb_all(:, 46:57);
    'Hyb_Fusion',   'Hybrid (M1-M4)',  'Fusion ROI (57)',     X_hyb_all(:, 1:57)
};

ablationRes = struct();
fprintf('  %-15s | %-16s | %-18s | Train%% | Test%%  | 5-Fold CV%% | Macro-F1\n', ...
    'Kode', 'Pipeline', 'Fitur');
for ai = 1:size(ablationConfigs, 1)
    codeKey = ablationConfigs{ai, 1};
    pipeLbl = ablationConfigs{ai, 2};
    featLbl = ablationConfigs{ai, 3};
    Xsub    = ablationConfigs{ai, 4};

    rng(160, 'twister');
    mdlA = train_svm_model(Xsub(trainIdx, :), yTrain, cats);
    predTr = predict(mdlA, Xsub(trainIdx, :));
    [predTe, scoreTe] = predict_with_probs(mdlA, Xsub(testIdx, :), cats);
    cvAcc = run_5fold_cv(Xsub, yAll, cats, 'svm');
    evA = compute_full_metrics(yTest, predTe, scoreTe, cats, costMatrix);

    accTr = mean(predTr == yTrain);
    ablationRes.(codeKey) = struct( ...
        'code', codeKey, 'pipeline', pipeLbl, 'feature', featLbl, ...
        'nFeat', size(Xsub, 2), 'accTrain', accTr, 'accTest', evA.accuracy, ...
        'cvMean', mean(cvAcc), 'cvStd', std(cvAcc), ...
        'macroPrecision', evA.macroPrecision, 'macroRecall', evA.macroRecall, ...
        'macroF1', evA.macroF1, 'macroAUC', evA.macroAUC, 'totalCost', evA.totalCost);

    fprintf('  %-15s | %-16s | %-18s | %5.1f%% | %5.1f%% | %5.1f%% +/-%4.1f | %5.1f%%\n', ...
        codeKey, pipeLbl, featLbl, 100*accTr, 100*evA.accuracy, ...
        100*mean(cvAcc), 100*std(cvAcc), 100*evA.macroF1);
end

% =========================================================================
% 5. PELATIHAN & EVALUASI LENGKAP 3 MODEL KLASIFIKASI (HYBRID FUSION 57 FITUR)
%    Model 1: Multiclass SVM (ECOC RBF)
%    Model 2: K-Nearest Neighbor (k-NN, k=5, Cosine)
%    Model 3: Neural Network / Multilayer Perceptron (MLP)
%    + Simpan juga versi Original (untuk pembandingan langsung di GUI!)
% =========================================================================
fprintf('\n[5. PELATIHAN & EVALUASI 3 CLASSIFIER PADA PIPELINE HYBRID TERINTEGRASI]\n');

modelKeys  = {'SVM', 'KNN', 'MLP'};
modelNames = {'Multiclass SVM (ECOC RBF)', 'K-Nearest Neighbor (k-NN, k=5)', 'Neural Network (MLP)'};

trainedHybrid = struct();
trainedOrig   = struct();
modelEval     = struct();
rocCurves     = struct();

for mi = 1:3
    mKey  = modelKeys{mi};
    mName = modelNames{mi};
    rng(160, 'twister');

    switch mKey
        case 'SVM'
            mdlH = train_svm_model(X_hyb_all(trainIdx, :), yTrain, cats);
            mdlO = train_svm_model(X_orig_all(trainIdx, :), yTrain, cats);
            cvFolds = run_5fold_cv(X_hyb_all, yAll, cats, 'svm');
        case 'KNN'
            mdlH = train_knn_model(X_hyb_all(trainIdx, :), yTrain, cats);
            mdlO = train_knn_model(X_orig_all(trainIdx, :), yTrain, cats);
            cvFolds = run_5fold_cv(X_hyb_all, yAll, cats, 'knn');
        case 'MLP'
            mdlH = train_mlp_model(X_hyb_all(trainIdx, :), yTrain, cats);
            mdlO = train_mlp_model(X_orig_all(trainIdx, :), yTrain, cats);
            cvFolds = run_5fold_cv(X_hyb_all, yAll, cats, 'mlp');
    end

    trainedHybrid.(mKey) = mdlH;
    trainedOrig.(mKey)   = mdlO;

    % Evaluasi Training (Resubstitution Error) vs Testing (Generalization Error)
    [predTr, ~]      = predict_with_probs(mdlH, X_hyb_all(trainIdx, :), cats);
    [predTe, probTe] = predict_with_probs(mdlH, X_hyb_all(testIdx, :), cats);
    [pred15, prob15] = predict_with_probs(mdlH, X_hyb_all(test15Idx, :), cats);

    accTrain = mean(predTr == yTrain);
    errTrain = 1 - accTrain;

    ev = compute_full_metrics(yTest, predTe, probTe, cats, costMatrix);
    ev.modelKey    = mKey;
    ev.modelName   = mName;
    ev.accTrain    = accTrain;
    ev.errTrain    = errTrain;
    ev.errTest     = 1 - ev.accuracy;
    ev.overfitGap  = accTrain - ev.accuracy;
    ev.cvFolds     = cvFolds;
    ev.cvMean      = mean(cvFolds);
    ev.cvStd       = std(cvFolds);
    ev.acc15       = mean(pred15 == yAll(test15Idx));
    ev.pred15      = cellstr(pred15);
    ev.prob15      = prob15;

    % Evaluasi versi Original pada model yang sama
    [predTeO, probTeO] = predict_with_probs(mdlO, X_orig_all(testIdx, :), cats);
    evO = compute_full_metrics(yTest, predTeO, probTeO, cats, costMatrix);
    ev.origAccTest   = evO.accuracy;
    ev.origMacroF1   = evO.macroF1;
    ev.origTotalCost = evO.totalCost;

    modelEval.(mKey) = ev;
    rocCurves.(mKey) = ev.roc;

    fprintf('\n--- %s ---\n', mName);
    fprintf('  Train Acc : %5.2f%% (Resub Error: %5.2f%%)\n', 100*ev.accTrain, 100*ev.errTrain);
    fprintf('  Test  Acc : %5.2f%% (Gen   Error: %5.2f%%) | Gap: %+5.2f%%\n', ...
        100*ev.accuracy, 100*ev.errTest, 100*ev.overfitGap);
    fprintf('  5-Fold CV : %5.2f%% +/- %4.2f%% | Uji-15 Acc: %5.2f%%\n', ...
        100*ev.cvMean, 100*ev.cvStd, 100*ev.acc15);
    fprintf('  Macro     : Prec=%.2f%% | Rec=%.2f%% | Spec=%.2f%% | F1=%.2f%% | AUC=%.4f\n', ...
        100*ev.macroPrecision, 100*ev.macroRecall, 100*ev.macroSpecificity, ...
        100*ev.macroF1, ev.macroAUC);
    fprintf('  Cost-Sens : Total Cost = %d (Rata-rata Cost/Sampel = %.3f) | vs Original Acc=%.2f%%, Cost=%d\n', ...
        ev.totalCost, ev.meanCost, 100*ev.origAccTest, ev.origTotalCost);
    fprintf('  Confusion Matrix (Baris=Actual, Kolom=Predicted):\n');
    disp(array2table(ev.cmRaw, 'RowNames', cats, 'VariableNames', cats));
end

% Tentukan model terbaik berdasarkan Test Accuracy (tie-breaker: Macro F1 -> rendah Cost)
scoreRank = zeros(1, 3);
for mi = 1:3
    ev = modelEval.(modelKeys{mi});
    scoreRank(mi) = ev.accuracy * 1000 + ev.macroF1 * 100 - ev.meanCost;
end
[~, bestIdx] = max(scoreRank);
bestModelKey = modelKeys{bestIdx};
fprintf('\n=== MODEL TERBAIK PROYEK AKHIR: %s (Test Acc=%.2f%%, Macro-F1=%.2f%%, AUC=%.4f, Cost=%d) ===\n', ...
    modelEval.(bestModelKey).modelName, 100*modelEval.(bestModelKey).accuracy, ...
    100*modelEval.(bestModelKey).macroF1, modelEval.(bestModelKey).macroAUC, ...
    modelEval.(bestModelKey).totalCost);

% =========================================================================
% 6. SIMPAN MODEL UNTUK GUI & EKSPOR DATA JSON UNTUK BUILDER LAPORAN
% =========================================================================
test15Paths = imdsOrig.Files(test15Idx);
test15Names = cell(numel(test15Idx), 1);
for k = 1:numel(test15Idx)
    [~, fn, ext] = fileparts(test15Paths{k});
    test15Names{k} = [fn ext];
end
test15True = cellstr(yAll(test15Idx));

% Simpan berkas model ringkas agar SmartWaste_GUI.m dapat langsung memuatnya
easModel = struct();
easModel.categories     = cats;
easModel.bestModelKey   = bestModelKey;
easModel.hybridModels   = trainedHybrid;
easModel.originalModels = trainedOrig;
easModel.modelEval      = modelEval;
easModel.costMatrix     = costMatrix;
easModel.test15Names    = test15Names;
easModel.test15True     = test15True;
easModel.test15RelPaths = cell(numel(test15Idx), 1);
for k = 1:numel(test15Idx)
    easModel.test15RelPaths{k} = fullfile(test15True{k}, test15Names{k});
end

save('smartwaste_eas_model.mat', 'easModel');
save('eas_workspace_full.mat', 'easModel', 'ablationRes', 'sampleVis', 'rocCurves', ...
     'enhEntOrig', 'enhEntHyb', 'enhStdOrig', 'enhStdHyb', 'enhGrdOrig', 'enhGrdHyb', ...
     'segAreaHyb', 'segAreaOtsu', 'segDeHyb', 'segEdgeHyb', 'segCcOtsu', 'segCcClean', ...
     'mseNoisy', 'psnrNoisy', 'ssimNoisy', 'mseRest', 'psnrRest', 'ssimRest', ...
     'test15Paths', 'test15Names', 'test15True', 'cats');

% Susun struct JSON bersih (tanpa array ROC besar yang berulang, simpan titik penting)
reportData = struct();
reportData.project   = 'SmartWaste Classifier - EAS Pengolahan Citra Digital';
reportData.members   = { ...
    struct('name', 'Surya Maulana Akhmad', 'nim', '240411100160'), ...
    struct('name', 'Reno Syaelendra',      'nim', '240411100020')};
reportData.class     = 'Pengolahan Citra B';
reportData.lecturer  = 'Fifin Ayu Mufarroha, S.Kom., M.Kom.';
reportData.categories = cats;
reportData.nTotal    = nFiles;
reportData.nTrain    = numel(trainIdx);
reportData.nTest     = numel(testIdx);
reportData.bestModelKey = bestModelKey;
reportData.costMatrix   = costMatrix;

reportData.stage1 = struct( ...
    'meanEntOrig', mean(enhEntOrig), 'meanEntHyb', mean(enhEntHyb), ...
    'meanStdOrig', mean(enhStdOrig), 'meanStdHyb', mean(enhStdHyb), ...
    'meanGradOrig', mean(enhGrdOrig), 'meanGradHyb', mean(enhGrdHyb), ...
    'restoration', struct('classes', {cats}, 'mseNoisy', mseNoisy, 'psnrNoisy', psnrNoisy, ...
        'ssimNoisy', ssimNoisy, 'mseRest', mseRest, 'psnrRest', psnrRest, 'ssimRest', ssimRest));

reportData.stage2 = struct( ...
    'meanAreaHyb', mean(segAreaHyb), 'meanAreaOtsu', mean(segAreaOtsu), ...
    'meanDeltaE', mean(segDeHyb), 'meanEdgeAlign', mean(segEdgeHyb), ...
    'meanCompRaw', mean(segCcRaw), 'meanCompOtsu', mean(segCcOtsu), ...
    'meanCompClean', mean(segCcClean), 'meanSkelPx', mean(segSkelPx), ...
    'meanEndPts', mean(segEndPts));

sampleSummary = cell(1, nCats);
for ci = 1:nCats
    sampleSummary{ci} = struct( ...
        'className', sampleVis{ci}.className, ...
        'fileName',  sampleVis{ci}.fileName, ...
        'enhInfo',   sampleVis{ci}.enhInfo, ...
        'segInfo',   sampleVis{ci}.segInfo, ...
        'featMeta',  sampleVis{ci}.featMeta);
end
reportData.samples  = sampleSummary;
reportData.ablation = ablationRes;

% Strip roc curves arrays from JSON for compact readability, keep AUC per class
evalClean = struct();
for mi = 1:3
    mk = modelKeys{mi};
    evC = modelEval.(mk);
    evC = rmfield(evC, 'roc');
    evalClean.(mk) = evC;
end
reportData.models      = evalClean;
reportData.test15Names = test15Names;
reportData.test15True  = test15True;

fid = fopen('eas_report_data.json', 'w', 'n', 'UTF-8');
fwrite(fid, jsonencode(reportData), 'char');
fclose(fid);

diary off;

if ~(exist('SKIP_PLOTS', 'var') && SKIP_PLOTS)
    render_eas_figures;
end
disp('EAS_PIPELINE_COMPLETE_OK');

% =========================================================================
% FUNGSI PEMBANTU PELATIHAN, PREDIKSI, CV, & METRIK EVALUASI PERTEMUAN 15
% =========================================================================
function mdl = train_svm_model(X, y, cats)
t = templateSVM('KernelFunction', 'rbf', 'KernelScale', 'auto', ...
    'BoxConstraint', 2.0, 'Standardize', true);
mdl = fitcecoc(X, y, 'Learners', t, 'ClassNames', cats, 'FitPosterior', true);
end

function mdl = train_knn_model(X, y, cats)
mdl = fitcknn(X, y, 'NumNeighbors', 5, 'Distance', 'cosine', ...
    'DistanceWeight', 'squaredinverse', 'Standardize', true, 'ClassNames', cats);
end

function mdl = train_mlp_model(X, y, cats)
if exist('fitcnet', 'file')
    mdl = fitcnet(X, y, 'LayerSizes', [64 32], 'Activations', 'relu', ...
        'Standardize', true, 'Lambda', 0.02, 'IterationLimit', 300, ...
        'ClassNames', cats);
else
    % Fallback linear ECOC apabila fitcnet tidak tersedia di lisensi
    t = templateSVM('KernelFunction', 'linear', 'Standardize', true);
    mdl = fitcecoc(X, y, 'Learners', t, 'ClassNames', cats, 'FitPosterior', true);
end
end

function [pred, probs] = predict_with_probs(mdl, X, cats)
[pred, rawScores] = predict(mdl, X);
% Konversi skor menjadi probabilitas [0, 1] per baris
if isa(mdl, 'ClassificationECOC')
    try
        [~, ~, ~, post] = predict(mdl, X);
        if ~isempty(post) && all(isfinite(post(:)))
            probs = post;
        else
            probs = softmax_rows(rawScores);
        end
    catch
        probs = softmax_rows(rawScores);
    end
else
    if all(rawScores(:) >= 0) && all(abs(sum(rawScores, 2) - 1) < 1e-2)
        probs = rawScores;
    else
        probs = softmax_rows(rawScores);
    end
end
probs(~isfinite(probs)) = 1 / numel(cats);
pred = categorical(pred, cats);
end

function P = softmax_rows(S)
S = double(S);
S = bsxfun(@minus, S, max(S, [], 2));
E = exp(S);
P = bsxfun(@rdivide, E, sum(E, 2) + eps);
end

function cvAcc = run_5fold_cv(X, y, cats, mtype)
K = 5;
n = numel(y);
foldId = zeros(n, 1);
rng(160, 'twister');
for ci = 1:numel(cats)
    idxC = find(y == cats{ci});
    perm = idxC(randperm(numel(idxC)));
    for k = 1:numel(perm)
        foldId(perm(k)) = mod(k - 1, K) + 1;
    end
end
cvAcc = zeros(1, K);
for f = 1:K
    te = (foldId == f);
    tr = ~te;
    rng(160 + f, 'twister');
    switch lower(mtype)
        case 'svm', mf = train_svm_model(X(tr, :), y(tr), cats);
        case 'knn', mf = train_knn_model(X(tr, :), y(tr), cats);
        case 'mlp', mf = train_mlp_model(X(tr, :), y(tr), cats);
    end
    pf = predict(mf, X(te, :));
    cvAcc(f) = mean(categorical(pf, cats) == y(te));
end
end

function ev = compute_full_metrics(yTrue, yPred, probs, cats, costMatrix)
nC = numel(cats);
cmRaw = zeros(nC, nC);
for i = 1:numel(yTrue)
    r = find(strcmp(cats, char(yTrue(i))), 1);
    c = find(strcmp(cats, char(yPred(i))), 1);
    cmRaw(r, c) = cmRaw(r, c) + 1;
end
rowSum = sum(cmRaw, 2);
cmNorm = bsxfun(@rdivide, cmRaw, max(rowSum, 1));
Ntot = sum(cmRaw(:));
accuracy = sum(diag(cmRaw)) / max(Ntot, 1);

prec = zeros(1, nC); rec = zeros(1, nC); spec = zeros(1, nC);
f1 = zeros(1, nC); fprArr = zeros(1, nC); fnrArr = zeros(1, nC);
aucArr = zeros(1, nC);
rocStruct = cell(1, nC);

for ci = 1:nC
    TP = cmRaw(ci, ci);
    FN = sum(cmRaw(ci, :)) - TP;
    FP = sum(cmRaw(:, ci)) - TP;
    TN = Ntot - TP - FN - FP;

    prec(ci)   = TP / max(TP + FP, eps);
    rec(ci)    = TP / max(TP + FN, eps);
    spec(ci)   = TN / max(TN + FP, eps);
    f1(ci)     = 2 * prec(ci) * rec(ci) / max(prec(ci) + rec(ci), eps);
    fprArr(ci) = FP / max(FP + TN, eps);
    fnrArr(ci) = FN / max(FN + TP, eps);

    % Hitung Kurva ROC One-vs-Rest & AUC (trapezoidal exact)
    yBin = double(yTrue == cats{ci});
    sc   = probs(:, ci);
    [fprC, tprC, aucVal] = compute_roc_binary(yBin, sc);
    aucArr(ci) = aucVal;
    rocStruct{ci} = struct('fpr', fprC, 'tpr', tprC, 'auc', aucVal);
end

totalCost = sum(sum(cmRaw .* costMatrix));
meanCost  = totalCost / max(Ntot, 1);

ev = struct();
ev.cmRaw            = cmRaw;
ev.cmNorm           = cmNorm;
ev.accuracy         = accuracy;
ev.errorRate        = 1 - accuracy;
ev.perClassPrec     = prec;
ev.perClassRec      = rec;
ev.perClassSpec     = spec;
ev.perClassF1       = f1;
ev.perClassFPR      = fprArr;
ev.perClassFNR      = fnrArr;
ev.perClassAUC      = aucArr;
ev.macroPrecision   = mean(prec);
ev.macroRecall      = mean(rec);
ev.macroSpecificity = mean(spec);
ev.macroF1          = mean(f1);
ev.macroFPR         = mean(fprArr);
ev.macroFNR         = mean(fnrArr);
ev.macroAUC         = mean(aucArr);
ev.totalCost        = totalCost;
ev.meanCost         = meanCost;
ev.roc              = rocStruct;
end

function [fpr, tpr, auc] = compute_roc_binary(yBin, scores)
[scSort, order] = sort(scores(:), 'descend');
ySort = yBin(order);
P = sum(ySort == 1);
N = sum(ySort == 0);
if P == 0 || N == 0
    fpr = [0; 1]; tpr = [0; 1]; auc = 0.5;
    return;
end
tpCum = cumsum(ySort == 1);
fpCum = cumsum(ySort == 0);
% Ambil titik unik per threshold
isLast = [diff(scSort) ~= 0; true];
tpr = [0; tpCum(isLast) / P];
fpr = [0; fpCum(isLast) / N];
auc = trapz(fpr, tpr);
end
