% =========================================================================
% TANGKAP VISUALISASI GUI SMARTWASTE & PAKETKAN SELURUH EKSPOR EAS
% =========================================================================
close all;
SmartWaste_GUI;
drawnow;
pause(1.5);

tmpOut = fullfile(tempdir, 'eas_figs');
if ~exist(tmpOut, 'dir'), mkdir(tmpOut); end

fGui = gcf;
try
    exportgraphics(fGui, fullfile(tmpOut, 'eas_fig7_gui_demo.png'), 'Resolution', 150);
catch
    fr = getframe(fGui);
    imwrite(fr.cdata, fullfile(tmpOut, 'eas_fig7_gui_demo.png'));
end
if exist(fullfile(tmpOut, 'eas_fig7_gui_demo.png'), 'file')
    dInfo = dir(fullfile(tmpOut, 'eas_fig7_gui_demo.png'));
    if dInfo.bytes == 0
        fr = getframe(fGui);
        imwrite(fr.cdata, fullfile(tmpOut, 'eas_fig7_gui_demo.png'));
    end
    copyfile(fullfile(tmpOut, 'eas_fig7_gui_demo.png'), 'eas_fig7_gui_demo.png');
end

exportFiles = {
    'eas_log.txt', ...
    'eas_report_data.json', ...
    'smartwaste_eas_model.mat', ...
    'eas_fig1_pipeline_5kelas.png', ...
    'eas_fig2_stage12_metrics.png', ...
    'eas_fig3_ablation_study.png', ...
    'eas_fig4_confusion_matrices.png', ...
    'eas_fig5_roc_and_models.png', ...
    'eas_fig6_test15_predictions.png', ...
    'eas_fig7_gui_demo.png'
};
existing = {};
for k = 1:numel(exportFiles)
    if exist(exportFiles{k}, 'file')
        d = dir(exportFiles{k});
        fprintf('  Export ready: %-34s (%d bytes)\n', exportFiles{k}, d.bytes);
        existing{end+1} = exportFiles{k}; %#ok<AGROW>
    else
        fprintf('  MISSING     : %s\n', exportFiles{k});
    end
end
zip('eas_exports.zip', existing);
disp('EAS_EXPORTS_ZIP_OK');
