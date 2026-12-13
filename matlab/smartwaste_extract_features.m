function [featVec, parts, meta] = smartwaste_extract_features(Iin, BW_clean, segInfo)
% =========================================================================
% TAHAP 3: IMAGE DESCRIPTION / FEATURE EXTRACTION ROI (MODUL 4 & MODUL 5)
% Proyek Akhir EAS : SmartWaste Classifier
% Kelompok         : Surya Maulana Akhmad (240411100160)
%                    Reno Syaelendra      (240411100020)
% Kelas            : Pengolahan Citra B - Teknik Informatika UTM
% =========================================================================
% Mengekstraksi 57 fitur diskriminatif langsung dari citra Tahap 1 (Iin)
% dan mask objek hasil segmentasi Tahap 2 (BW_clean):
%   1) Color ROI Descriptor (21 fitur):
%      Statistik CIELAB (Mean, Std, Skew, Q25, Q75) + HSV (Mean, Std)
%      khusus pada piksel foreground objek (bebas gangguan latar belakang).
%   2) Texture ROI Descriptor (24 fitur):
%      GLCM 4 orientasi (0, 45, 90, 135 deg) x 4 properti (Contrast,
%      Correlation, Energy, Homogeneity) = 16 fitur + 4 Mean + 4 Range
%      rotasi-invarian pada BoundingBox ROI objek tersegmentasi.
%   3) Region & Morphology Descriptor (12 fitur):
%      AreaRatio, Circularity, Eccentricity, Extent, Solidity, AspectRatio,
%      OrientationNorm, PerimeterNorm, Compactness, SkelRatio, EndPtsNorm,
%      dan Convexity/BoundaryRatio dari Modul 4.
% =========================================================================

if size(Iin, 3) == 1
    Iin = cat(3, Iin, Iin, Iin);
end
if ~isa(Iin, 'uint8')
    Iin = im2uint8(Iin);
end

[M, N, ~] = size(Iin);
if nargin < 2 || isempty(BW_clean)
    [BW_clean, ~, segInfo] = smartwaste_segment_hybrid(Iin, 'hybrid');
elseif nargin < 3 || isempty(segInfo)
    [~, ~, segInfo] = smartwaste_segment_hybrid(Iin, 'hybrid');
end

fg = BW_clean(:);
if sum(fg) < 20
    fg = true(M * N, 1);
end

% -------------------------------------------------------------------------
% 1. COLOR ROI DESCRIPTOR (CIELAB + HSV pada piksel foreground objek) = 21
% -------------------------------------------------------------------------
Ilab = rgb2lab(Iin);
Ihsv = rgb2hsv(Iin);

labPix = reshape(double(Ilab), M * N, 3);
hsvPix = reshape(double(Ihsv), M * N, 3);
labFg  = labPix(fg, :);
hsvFg  = hsvPix(fg, :);

colorLabStats = zeros(1, 15);
for ch = 1:3
    v = labFg(:, ch);
    mu = mean(v);
    sd = std(v);
    if sd > 1e-8
        sk = mean(((v - mu) / sd).^3);
    else
        sk = 0;
    end
    sv = sort(v);
    nV = numel(sv);
    q25 = sv(max(1, round(0.25 * nV)));
    q75 = sv(min(nV, round(0.75 * nV)));
    base = (ch - 1) * 5;
    colorLabStats(base + 1 : base + 5) = [mu, sd, sk, q25, q75];
end

% Statistik HSV: gunakan rata-rata sirkular untuk Hue agar stabil di 0/1
hAng = 2 * pi * hsvFg(:, 1);
hMeanSin = mean(sin(hAng));
hMeanCos = mean(cos(hAng));
sMean = mean(hsvFg(:, 2)); sStd = std(hsvFg(:, 2));
vMean = mean(hsvFg(:, 3)); vStd = std(hsvFg(:, 3));
colorHsvStats = [hMeanSin, hMeanCos, sMean, sStd, vMean, vStd];

featColor = [colorLabStats, colorHsvStats];  % 1x21

% -------------------------------------------------------------------------
% 2. TEXTURE ROI DESCRIPTOR (GLCM 4 Arah pada BoundingBox ROI Objek) = 24
% -------------------------------------------------------------------------
if isfield(segInfo, 'I_crop_gray') && ~isempty(segInfo.I_crop_gray)
    I_roi_gray = segInfo.I_crop_gray;
else
    I_roi_gray = rgb2gray(Iin);
end
if min(size(I_roi_gray)) < 8
    I_roi_gray = rgb2gray(Iin);
end

offsets = [0 1; -1 1; -1 0; -1 -1];
glcms = graycomatrix(I_roi_gray, 'Offset', offsets, 'NumLevels', 16, 'Symmetric', true);
stGlcm = graycoprops(glcms, {'Contrast', 'Correlation', 'Energy', 'Homogeneity'});

cArr = stGlcm.Contrast(:)';
rArr = stGlcm.Correlation(:)';
eArr = stGlcm.Energy(:)';
hArr = stGlcm.Homogeneity(:)';
rArr(~isfinite(rArr)) = 0;

glcmMeans  = [mean(cArr), mean(rArr), mean(eArr), mean(hArr)];
glcmRanges = [max(cArr)-min(cArr), max(rArr)-min(rArr), max(eArr)-min(eArr), max(hArr)-min(hArr)];

featTexture = [cArr, rArr, eArr, hArr, glcmMeans, glcmRanges];  % 1x24

% -------------------------------------------------------------------------
% 3. REGION & MORPHOLOGY DESCRIPTOR (regionprops + skeleton Modul 4) = 12
% -------------------------------------------------------------------------
if isfield(segInfo, 'regionTable') && ~isempty(segInfo.regionTable) && height(segInfo.regionTable) > 0
    st = segInfo.regionTable;
else
    st = regionprops('table', BW_clean, 'Area', 'Circularity', 'Eccentricity', ...
        'Extent', 'MajorAxisLength', 'MinorAxisLength', 'Orientation', 'Perimeter', 'Solidity');
end

if height(st) > 0
    [~, iMax] = max(st.Area);
    areaPx  = st.Area(iMax);
    circ    = st.Circularity(iMax);
    ecc     = st.Eccentricity(iMax);
    ext     = st.Extent(iMax);
    sol     = st.Solidity(iMax);
    majL    = max(st.MajorAxisLength(iMax), 1e-3);
    minL    = max(st.MinorAxisLength(iMax), 1e-3);
    oriNorm = abs(st.Orientation(iMax)) / 90;
    perim   = max(st.Perimeter(iMax), 1e-3);
    aspRat  = min(majL / minL, 10);
    comp    = min(4 * pi * areaPx / (perim^2), 2);
    areaRat = areaPx / (M * N);
    perNorm = perim / (2 * (M + N));
else
    areaPx = 1; circ = 0; ecc = 0; ext = 0; sol = 0;
    oriNorm = 0; aspRat = 1; comp = 0; areaRat = 0; perNorm = 0;
end

if isfield(segInfo, 'skelPx')
    skelPx = segInfo.skelPx;
    endPts = segInfo.endPts;
    nComp  = segInfo.numCompRaw;
else
    skelPx = 0; endPts = 0; nComp = 1;
end
skelRat = min(skelPx / max(sqrt(areaPx), 1), 20);
endNorm = min(endPts / 20, 5);
fragLog = log1p(nComp);

featRegion = [areaRat, circ, ecc, ext, sol, aspRat, oriNorm, perNorm, ...
              comp, skelRat, endNorm, fragLog];  % 1x12

% Gabungkan vektor fitur akhir (57 dimensi) & bersihkan NaN/Inf
featColor(~isfinite(featColor))     = 0;
featTexture(~isfinite(featTexture)) = 0;
featRegion(~isfinite(featRegion))   = 0;
featVec = double([featColor, featTexture, featRegion]);

parts = struct();
parts.color   = featColor;
parts.texture = featTexture;
parts.region  = featRegion;

if nargout > 2
    meta = struct();
    meta.nColor      = numel(featColor);
    meta.nTexture    = numel(featTexture);
    meta.nRegion     = numel(featRegion);
    meta.nTotal      = numel(featVec);
    meta.labMean     = [colorLabStats(1), colorLabStats(6), colorLabStats(11)];
    meta.hsvMean     = [atan2(hMeanSin, hMeanCos)/(2*pi), sMean, vMean];
    meta.glcmMean    = glcmMeans; % [Contrast, Correlation, Energy, Homogeneity]
    meta.areaPct     = 100 * areaRat;
    meta.circularity = circ;
    meta.solidity    = sol;
    meta.eccentricity= ecc;
    meta.aspectRatio = aspRat;
    meta.skelPx      = skelPx;
    meta.endPts      = endPts;
end
end
