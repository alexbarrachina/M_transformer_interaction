#===================================================================================================
# Monster Genie models Python module
# info about models available 
# 
# Copyright 2025 Alex Barrachina
#
# Based on Project Los Angeles / Tegridy Code 2025
# https://github.com/asigalov61/monsterpianotransformer
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.'''
#===================================================================================================


#===================================================================================================

MODELS_PARAMETERS = {
'tester': {
        'model_type': 'autoencoder_w_encoder_antic',
        'description': 'tester. light model not trained',
        'ckpt_file_name': './save_models/tester.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.01,
        'loss_deviate': 0.01
    },
    'light': {
        'model_type': 'autoencoder_w_encoder_antic',
        'description': ' light test version (without velocity) trained for 40 epochs on full Monster Piano dataset.',
        'ckpt_file_name': './save_models/model_checkpoint_39_eps_3292342_steps_0.6787_loss_0.783_acc.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.1,
        'loss_deviate': 0.01
        },
    'full': {
        'model_type': 'autoencoder_w_encoder_antic',
        'description': 'the full model, trained for 40 epochs on full Monster Piano dataset.',
        'ckpt_file_name': './save_models/model_checkpoint_39_eps_3292342_steps_0.6787_loss_0.783_acc.pth',
        'seq_len': 2048,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.01,
        'loss_deviate': 0.01
        },
    'encoder_light_mar14': {
        'model_type': 'encoder_only',
        'description': 'encoder only, for testing melodic contour loss., light dataset, 39_eps_82603_steps_0.0038_loss_0.0_acc',
        'train_log': '39_eps_82603_steps_0.0038_loss_0.0_acc',
        'ckpt_file_name': './save_models/encoder_light_mar14.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.1,
        'loss_deviate': 0.01
        },
    'encoder_full': {
        'model_type': 'encoder_only',
        'description': 'encoder only, for testing melodic contour loss., full dataset',
        'ckpt_file_name': './save_models/model_checkpoint_9_eps_759772_steps_0.0039_loss_0.0_acc.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.1,
        'loss_deviate': 0.01
        },
    'encoder_orig': {
        'model_type': 'encoder_only',
        'description': 'encoder only, original genie implemetation, full dataset, light model',
        'train_log': '5_eps_422096_steps_0.0021_loss_0.0_acc',
        'ckpt_file_name': './save_models/encoder_orig_mar15.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.1,
        'loss_deviate': 0.01
        },
    'encoder_new_loss_mar17': {
        'model_type': 'encoder_only',
        'description': 'encoder only, new loss functionalities, full dataset, light model',
        'train_log': '9_eps_82603_steps_0.0114_loss_0.0_acc',
        'ckpt_file_name': './save_models/encoder_new_loss_mar17.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.1,
        'loss_deviate': 0.01
        },
    'full_mar18': {
        'model_type': 'autoencoder_w_encoder_antic',
        'description': 'full model, new loss functionalities, full dataset',
        'train_log': '2_eps_42335_steps_0.0129_loss_0.0_acc',
        'ckpt_file_name': './save_models/full_mar18.pth',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.1,
        'loss_deviate': 0.01
        },
    'light_mar24': {
        'model_type': 'autoencoder_w_encoder_antic',
        'description': 'light model, new loss functionalities, full dataset',
        'train_log': '3_eps_253258_steps_2.4025_loss_0.8244_acc',
        'ckpt_file_name': './save_models/model_checkpoint_4_eps_337677_steps_3.2628_loss_0.8016_acc.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.1,
        'loss_deviate': 0.01
        },
    'light_mar26_only_butt_loss': {
        'model_type': 'autoencoder_w_encoder_antic',
        'description': 'light model, only button loss, no recons, light dataset, 39_eps_82603_steps_0.0107_loss_0.0158_acc',
        'train_log': '39_eps_82603_steps_0.0107_loss_0.0158_acc',
        'ckpt_file_name': './save_models/model_checkpoint_39_eps_82603_steps_0.0107_loss_0.0158_acc.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.1,
        'loss_deviate': 0.01
        },
    'light_mar26_only_recon_loss': {
        'model_type': 'autoencoder_w_encoder_antic',
        'description': 'light model, only recons loss, no button loss , light dataset, 34_eps_72013_steps_0.3459_loss_0.8914_acc',
        'train_log': '34_eps_72013_steps_0.3459_loss_0.8914_acc',
        'ckpt_file_name': './save_models/model_checkpoint_34_eps_72013_steps_0.3459_loss_0.8914_acc.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.1,
        'loss_deviate': 0.01
        },
    'light_mar27_decoder_only': {
        'model_type': 'decoder_only',
        'description': 'light model, decoder only, no encoder, no button loss, light dataset',
        'train_log': '20_eps_1738381_steps_0.7658_loss_0.7768_acc',
        'ckpt_file_name': './save_models/light_mar27_decoder_only.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.1,
        'loss_deviate': 0.01
        },
    'big_mar28_decoder_only': {
        'model_type': 'decoder_only',
        'description': 'big model, decoder only, no encoder, no button loss, big dataset, early interruption on',
        'train_log': '7_eps_153170_steps_0.8395_loss_0.7523_acc',
        'ckpt_file_name': './save_models/big_mar28_decoder_only.pth',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.1,
        'loss_deviate': 0.01
        },
    'light_apr3_decoder_only_no_dur_cont_dtime': {
        'model_type': 'decoder_only',
        'description': 'light model, decoder only, no encoder, no button loss, no duration, light dataset 1%, interruption before overfitting on',
        'train_log': '12_eps_25417_steps_0.8986_loss_0.7389_acc',
        'ckpt_file_name': './save_models/light_apr3_decoder_only_no_dur_cont_dtime.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.1,
        'loss_deviate': 0.01
        },
    'full_apr4_decoder_only_no_dur': {
        'model_type': 'decoder_only',
        'description': 'full model, decoder only, no encoder, no button loss, no duration, full dataset 20%',
        'train_log': '1_eps_26233_steps_1.1316_loss_0.6802_acc',
        'ckpt_file_name': './save_models/full_apr4_decoder_only_no_dur.pth',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.1,
        'loss_deviate': 0.01
        },          
    'light__apr4_autoencoder': {
        'model_type': 'autoencoder_w_encoder_antic',
        'description': 'light model, autoencoder, no encoder, no button loss, light dataset',
        'train_log': '2_eps_1738381_steps_0.7658_loss_0.7768_acc',
        'ckpt_file_name': './save_models/light__apr4_autoencoder.pth',
        'seq_len': 2048,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.1,
        'loss_deviate': 0.01
        },
    'full_apr7_autoencoder': {
        'model_type': 'autoencoder_w_encoder_antic',
        'description': 'full model, autoencoder, no encoder, no button loss, full dataset',
        'train_log': '1_eps_26233_steps_1.1316_loss_0.6802_acc',
        'ckpt_file_name': './save_models/autoenc_apr7_full_0_eps_30001_steps_0.6359_loss_0.8169_acc.pth',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.1,
        'loss_deviate': 0.01
        },
    'light_apr7_autoencoder': {
        'model_type': 'autoencoder_w_encoder_antic',
        'description': 'light model, autoencoder, no encoder, no button loss, light dataset',
        'train_log': '39_eps_82603_steps_0.4157_loss_0.9494_acc',
        'ckpt_file_name': './save_models/autoenc_apr7_light_deviate_39_eps_82603_steps_0.4157_loss_0.9494_acc.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.1,
        'loss_deviate': 0.01,
        'dataset': 'light'
        },
    'full_apr24_hi_losses': {
        'model_type': 'autoencoder_w_encoder_antic',
        'description': 'full model, autoencoder, no encoder, no button loss, full dataset',
        'train_log': '11_eps_121112_steps_0.359_loss_0.8954_acc',
        'ckpt_file_name': './save_models/autoenc_apr24_full_hi_losses_11_eps_121112_steps_0.359_loss_0.8954_acc.pth',
        'seq_len': 512,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'dataset': 'full'
        },
    'full_tester': {
        'model_type': 'autoencoder_w_encoder_antic',
        'description': 'full model, autoencoder, no encoder, no button loss, full dataset',
        'train_log': '7_eps_2129_steps_0.6687_loss_0.817_acc',
        'ckpt_file_name':'./save_models/mai6_original_m_lo_losses_full_dataset_7_eps_2129_steps_0.6687_loss_0.817_acc.pth',
        'seq_len': 512,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'dataset': 'full'
        },
    'encoder_only': {
        'model_type': 'encoder_only',
        'description': 'encoder only, full dataset, light model, for testing',
        'train_log': '97_eps_9798_steps_0.0013_loss_0.0_acc',
        'ckpt_file_name': './save_models/encoder/mai27_encoder_button_concent_x10_97_eps_9798_steps_0.0013_loss_0.0_acc.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'dataset': 'full'
        },
    'full_giantmidi': {
        'model_type': 'autoencoder_w_encoder_antic',
        'description': 'full model, autoencoder, no encoder, no button loss, full dataset',
        'train_log': '990_eps_5946_steps_0.1842_loss_0.9458_acc',
        'ckpt_file_name': './save_models/mai14_hi_m_giantMIDI_data_990_eps_5946_steps_0.1842_loss_0.9458_acc.pth',
        'seq_len': 512,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'dataset': 'full'
        },
    'no_dtime_good_reference': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'full model, autoencoder, no encoder, no button loss, full dataset',
        'train_log': '2860_eps_20027_steps_0.13_loss_0.959_acc',
        'ckpt_file_name': './save_models/mai21_no_dtime_hi_multi_held_2860_eps_20027_steps_0.13_loss_0.959_acc.pth',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'dataset': 'full',
        'num_buttons': 12,
        },
    'no_dtime_19_buttons': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'full model, autoencoder, no encoder, no button loss, full dataset',
        'train_log': '19_eps_159951_steps_0.191_loss_0.959_acc',
        'ckpt_file_name': './save_models/mai27_19but_pitch_button_correlation_1220_eps_159951_steps_0.191_loss.pth',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'dataset': 'full',
        'num_buttons': 19,
        },   
    'no_dtime_8_buttons': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'full model, autoencoder, no encoder, no button loss, full dataset',
        'train_log': '',
        'ckpt_file_name': '',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'dataset': 'full',
        'num_buttons': 8,
        },   
    'encoder_only_antic': {
        'model_type': 'encoder_only_antic',
        'description': 'encoder only, with an error in dtime embedding, full dataset, light model',
        'train_log': '16_eps_657_steps_0.1721_loss_0.0_acc',
        'ckpt_file_name': './save_models/encoder/mai13_encoder_only_lo_m_multi_&_held_margin_1.0_deviate_1.0_16_eps_657_steps_0.1721_loss_0.0_acc.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'dataset': 'full'
        },
    'mai27_big_m_5buttons_original_loss': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'full model, autoencoder, no encoder, no button loss, full dataset',
        'train_log': '3_eps_1220_steps_0.013_loss_0.959_acc',
        'ckpt_file_name': './save_models/model_checkpoint_39_eps_82603_steps_0.0047_loss_0.0_acc.pth',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'dataset': 'full'
    },    
    'ultra_full': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'full model, autoencoder, no encoder, no button loss, full dataset',
        'train_log': '3_eps_1220_steps_0.013_loss_0.959_acc',
        'ckpt_file_name': './save_models/model_checkpoint_39_eps_82603_steps_0.0038_loss_0.0_acc.pth',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 6,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'dataset': 'full'
    },   

    'autoencoder_button_held': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'autoencoder, button held loss',
        'train_log': 'not yet trained',
        'ckpt_file_name': './save_models/autoencoder_button_held_900_eps_1802_steps_7.8132_loss_0.9062_acc.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.01,
        'loss_contour': 0.1,
        'loss_deviate': 0.01,
        'loss_button_held': 0.1,
        "loss_multi_step_perc": 0.,
        "loss_contour_perc": 1., # original genie contour loss
        "save_every": 15, # in epochs
        },  

    'win_correlation_loss': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'autoencoder, windowed correlation loss, no other contour losses',
        'train_log': 'not yet trained',
        'ckpt_file_name': './save_models/win_correlation_loss_120_eps_242_steps_0.8973_loss_0.5875_acc.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.,
        'loss_deviate': 0.01,
        'loss_button_held': 0.,
        "loss_multi_step_perc": 0.,
        "loss_contour_perc": 1., # original genie contour loss
        "loss_window_corr": 1.,
        "loss_recons": 0.5, # 1., original # Reconstruction loss
        "save_every": 15, # in epochs
        },   

    'original_genie': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'autoencoder, original genie loss, no other contour losses',
        'train_log': 'not yet trained',
        'ckpt_file_name': './save_models/original_genie_270_eps_542_steps_0.6156_loss_0.7336_acc.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 1.0,
        'loss_contour': 1.,
        'loss_deviate': 1.0,
        'loss_button_held': 0.,
        "loss_multi_step_perc": 0.,
        "loss_contour_perc": 1., # original genie contour loss
        "loss_window_corr": 0.,
        "loss_recons": 0.5, # 1., original # Reconstruction loss
        "save_every": 15, # in epochs
        },  
    'original_genie+loss_button_held': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'autoencoder, original genie loss, no other contour losses',
        'train_log': 'not yet trained',
        'ckpt_file_name': './save_models/original_genie+loss_button_held_105_eps_212_steps_0.7841_loss_0.6609_acc.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 1.0,
        'loss_contour': 1.,
        'loss_deviate': 1.0,
        'loss_button_held': 10.0,
        "loss_multi_step_perc": 0.,
        "loss_contour_perc": 1., # original genie contour loss
        "loss_window_corr": 0.,
        "loss_recons": 0.5, # 1., original # Reconstruction loss
        "save_every": 15, # in epochs
        },  
    'original_genie+loss_norm_pos': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'autoencoder, original genie loss, and normalized position loss',
        'train_log': 'not yet trained',
        'ckpt_file_name': './save_models/original_genie+loss_norm_pos_285_eps_572_steps_1.3977_loss_0.6414_acc.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 1.0,
        'loss_contour': 1.,
        'loss_deviate': 1.0,
        'loss_button_held': 1.0,
        "loss_multi_step_perc": 0.,
        "loss_contour_perc": 1., # original genie contour loss
        "loss_window_corr": 0.,
        "loss_recons": 1., # 1., original # Reconstruction loss
        "loss_norm_pos": 1.0,
        "save_every": 15, # in epochs
        },  
    'loss_norm_pos_10x': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'autoencoder, normalized position loss only',
        'train_log': 'not yet trained',
        'ckpt_file_name': './save_models/loss_norm_pos_150_eps_302_steps_9.7449_loss_0.6945_acc.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.,
        'loss_deviate': 0.0,
        'loss_button_held': 0.0,
        "loss_multi_step_perc": 0.,
        "loss_contour_perc": 1., # original genie contour loss
        "loss_window_corr": 0.,
        "loss_recons": 1., # 1., original # Reconstruction loss
        "loss_norm_pos": 10.0,
        "save_every": 15, # in epochs
        },  
    'test_w_dtime': {
        'model_type': 'autoencoder',
        'description': 'autoencoder, using dtime embedding, small model, original genie loss',
        'train_log': 'not yet trained',
        'ckpt_file_name': './save_models/test_w_dtime_390_eps_391_steps_0.6523_loss_0.7891_acc.pth',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'loss_button_held': 0.1,
        "loss_multi_step_perc": 0.,
        "loss_contour_perc": 1., # original genie contour loss
        "loss_window_corr": 0.,
        "loss_recons": 1., # 1., original # Reconstruction loss
        "save_every": 15, # in epochs
        },
    'contour+loss_norm_pos': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'autoencoder, normalized position loss only',
        'train_log': 'not yet trained',
        'ckpt_file_name': './save_models/contour+loss_norm_pos_585_eps_1172_steps_2.3291_loss_0.8602_acc.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'loss_button_held': 0.1,
        "loss_multi_step_perc": 0.,
        "loss_contour_perc": 1., # original genie contour loss
        "loss_window_corr": 0.,
        "loss_recons": 1., # 1., original # Reconstruction loss
        "loss_norm_pos": 5.0,
        "save_every": 15, # in epochs
        },
    'no_dtime_2buttons': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'full model, autoencoder, only 2 buttons',
        'train_log': '',
        'ckpt_file_name': './save_models/no_dtime_2buttons_135_eps_136_steps_1.8422_loss_0.4674_acc.pth',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'num_buttons': 2,
        'save_every': 15, # in epochs
        },
    'melody_arrow_v1': {
        'model_type': 'autoencoder_melody',
        'description': 'Melody autoencoder with arrow guidance. Uses melody-only pickles (channel 0). Old implementation, as arrows were treated as continuous scalars like buttons in original',
        'train_log': '',
        'ckpt_file_name': './save_models/melody_arrow_v1_75_eps_152_steps_2.2351_loss_0.8008_acc.pth',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_recons': 1.0,
        'loss_arrow_consistency': 0.1,  # Weight for arrow consistency loss (soft arrows + KL divergence)
        'arrow_soft_temp': 2.0,  # Temperature for soft arrow boundaries (lower = sharper)
        "dataset_train_path": "./Training-Data/giantmidi_full_melody_train", # './Training-Data/asigalov_train'
        "dataset_val_path": "./Training-Data/giantmidi_full_melody_test", # './Training-Data/asigalov_val'

        "save_every": 15, # in epochs
        },
    'melody_arrow_v2': {
        'model_type': 'autoencoder_melody',
        'description': 'Melody autoencoder with arrow guidance. Uses melody-only pickles (channel 0). New implementation, as arrows are treated as discrete embedded values, not continuous scalars like buttons in original',
        'train_log': '',
        'ckpt_file_name': './save_models/melody_arrow_v2_375_eps_376_steps_0.8684_loss_0.9911_acc.pth',
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_recons': 1.0,
        'loss_arrow_consistency': 0.1,  # Weight for arrow consistency loss (soft arrows + KL divergence)
        'arrow_soft_temp': 2.0,  # Temperature for soft arrow boundaries (lower = sharper)
        'pitch_history_dropout': 0.0,  # Dropout rate for pitch embeddings (0.0-1.0) to force arrow reliance
        "dataset_train_path": "./Training-Data/giantmidi_full_melody_train", # './Training-Data/asigalov_train'
        "dataset_val_path": "./Training-Data/giantmidi_full_melody_test", # './Training-Data/asigalov_val'

        "save_every": 15, # in epochs
        },
    'tester_arrow': {
        'model_type': 'autoencoder_melody',
        'description': 'Tester model for arrow consistency loss inspection.',
        'train_log': '',
        'ckpt_file_name': '',
        'seq_len': 32,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_recons': 1.0,
        'loss_arrow_consistency': 0.1,  # Weight for arrow consistency loss (soft arrows + KL divergence)
        'arrow_soft_temp': 2.0,  # Temperature for soft arrow boundaries (lower = sharper)
        "dataset_train_path": "./Training-Data/tester_train", # './Training-Data/asigalov_train'
        "dataset_val_path": "./Training-Data/tester_train", # './Training-Data/asigalov_val'
        "batch_size": 1,
        "save_every": 15, # in epochs
        },
    'melody_arrow_v3': {
        'model_type': 'autoencoder_melody',
        'description': 'Melody autoencoder with arrow guidance. Uses melody-only pickles (channel 0). New implementation, as arrows are treated as discrete embedded values, not continuous scalars like buttons in original. Soft_temp 1.0',
        'train_log': '',
        'ckpt_file_name': './save_models/melody_arrow_v3_795_eps_796_steps_14.3731_loss_0.8396_acc.pth',
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_recons': 1.0,
        'loss_arrow_consistency': 1.0,  # Weight for arrow consistency loss (soft arrows + KL divergence)
        'arrow_soft_temp': 1.0,  # Temperature for soft arrow boundaries (lower = sharper)
        'pitch_history_dropout': 0.0,  # Dropout rate for pitch embeddings (0.0-1.0) to force arrow reliance
        "dataset_train_path": "./Training-Data/giantmidi_full_melody_train", # './Training-Data/asigalov_train'
        "dataset_val_path": "./Training-Data/giantmidi_full_melody_test", # './Training-Data/asigalov_val'

        "save_every": 15, # in epochs
        },
    'melody_arrow_v4': {
        'model_type': 'autoencoder_melody',
        'description': 'Melody autoencoder with arrow guidance + pitch history dropout (30%) to force arrow reliance',
        'train_log': '',
        'ckpt_file_name': './save_models/melody_arrow_v4_540_eps_1084_steps_3.2021_loss_0.9431_acc.pth',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_recons': 1.0,
        'loss_arrow_consistency': 0.5,  # Weight for arrow consistency loss
        'arrow_soft_temp': 2.0,  # Temperature for soft arrow boundaries
        'pitch_history_dropout': 0.3,  # 30% of pitch embeddings are zeroed during training
        "dataset_train_path": "./Training-Data/giantmidi_full_melody_train",
        "dataset_val_path": "./Training-Data/giantmidi_full_melody_test",
        "save_every": 15,
        },
    'melody_arrow_v5': {
        'model_type': 'autoencoder_melody',
        'description': 'Melody autoencoder with fine+coarse arrow guidance (30percent coarse in contiguous spans)',
        'train_log': '',
        'ckpt_file_name': '',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_recons': 1.0,
        'loss_arrow_consistency': 0.2,  # Weight for arrow consistency loss (fine arrows)
        'arrow_soft_temp': 1.0,  # Temperature for soft arrow boundaries
        'pitch_history_dropout': 0.1,  # 30% of pitch embeddings are zeroed during training
        'coarse_arrow_ratio': 0.1,  # 30% of sequence uses coarse arrows in contiguous spans
        "dataset_train_path": "./Training-Data/giantmidi_full_melody_train",
        "dataset_val_path": "./Training-Data/giantmidi_full_melody_test",
        "save_every": 15,
        },
'melody_arrow_v6': {
    'model_type': 'autoencoder_melody',
    'description': 'High accuracy attempt: No dropout, fine arrows only',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 1024,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 6,           # Increased depth
    'heads': 32,
    'loss_recons': 1.0,
    'loss_arrow_consistency': 0.1,  # Minimal arrow constraint
    'arrow_soft_temp': 1.0,         # Sharper boundaries
    'pitch_history_dropout': 0.0,   # No dropout (full context)
    'coarse_arrow_ratio': 0.0,      # Fine arrows only (easier task)
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_test",
    "save_every": 15,
    },
'melody_arrow_v7': {
    'model_type': 'autoencoder_melody',
    'description': 'High accuracy attempt: dropout 10%, fine arrows only',
    'train_log': '',
    'ckpt_file_name': './save_models/melody_arrow_v7_375_eps_752_steps_0.5624_loss_0.969_acc.pth',
    'seq_len': 1024,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 6,           # Increased depth
    'heads': 32,
    'loss_recons': 1.0,
    'loss_arrow_consistency': 0.1,  # Minimal arrow constraint
    'arrow_soft_temp': 1.0,         # Sharper boundaries
    'pitch_history_dropout': 0.1,   # 10% dropout (full context)
    'coarse_arrow_ratio': 0.0,      # Fine arrows only (easier task)
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_test",
    "save_every": 15,
    },
'melody_arrow_v8': {
    'model_type': 'autoencoder_melody',
    'description': 'High accuracy attempt: dropout 10%, coarse arrows 10%',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 1024,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 6,           # Increased depth
    'heads': 32,
    'loss_recons': 1.0,
    'loss_arrow_consistency': 0.1,  # Minimal arrow constraint
    'arrow_soft_temp': 1.0,         # Sharper boundaries
    'pitch_history_dropout': 0.1,   # 10% dropout (full context)
    'coarse_arrow_ratio': 0.1,      # 10% coarse arrows (easier task)
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_test",
    "save_every": 15,
    },
 'melody_arrow_v9': {
    'model_type': 'autoencoder_melody',
    'description': 'High accuracy attempt: dropout 10%, coarse arrows 100%',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 1024,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 6,           # Increased depth
    'heads': 32,
    'loss_recons': 1.0,
    'loss_arrow_consistency': 0.1,  # Minimal arrow constraint
    'arrow_soft_temp': 1.0,         # Sharper boundaries
    'pitch_history_dropout': 0.1,   # 10% dropout (full context)
    'coarse_arrow_ratio': 1.0,      # 100% coarse arrows (easier task)
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_test",
    "save_every": 15,
    },
 'melody_arrow_v10': {
    'model_type': 'AE_melody_w_coarse_arrows',
    'description': 'High accuracy attempt: dropout 0%, coarse arrows 30%',
    'train_log': '',
    'ckpt_file_name': './save_models/melody_arrow_v10_135_eps_272_steps_0.4089_loss_0.8658_acc.pth',
    'seq_len': 1024,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,           
    'heads': 32,
    'loss_recons': 1.0,
    'loss_arrow_consistency': 0.1,  # Minimal arrow constraint
    'arrow_soft_temp': 2.0,         # Sharp boundaries
    'pitch_history_dropout': 0.0,   # 10% dropout (full context)
    'coarse_arrow_ratio': 0.3,      # 100% coarse arrows (easier task)
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_test",
    "save_every": 15,
    },
'melody_arrow_v11': {
    'model_type': 'AE_melody_w_coarse_arrows',
    'description': 'Options A+B+D: semantic init, direction loss, coarse direction aux loss',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 1024,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,           
    'heads': 32,
    'loss_recons': 1.0,
    'loss_arrow_consistency': 0.1,  # Direction-based comparison (Option B)
    'loss_coarse_direction': 0.5,   # Explicit coarse direction supervision (Option D)
    'arrow_soft_temp': 2.0,         # Sharp boundaries
    'pitch_history_dropout': 0.0,   # Full context
    'coarse_arrow_ratio': 0.3,      # 30% coarse arrows
    'no_influence_ratio': 0.0,      # No "no influence" arrows
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_test",
    "save_every": 15,
    },

'melody_arrow_v12': {
    'model_type': 'AE_melody_w_coarse_arrows',
    'description': 'Full arrow palette: 45% fine, 30% coarse, 25% no-influence',
    'train_log': '',
    'ckpt_file_name': './save_models/melody_arrow_v12_225_eps_452_steps_0.3688_loss_0.967_acc.pth',
    'seq_len': 1024,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,           
    'heads': 32,
    'loss_recons': 1.0,
    'loss_arrow_consistency': 0.1,  # Direction-based comparison (Option B)
    'loss_coarse_direction': 0.1,   # Explicit coarse direction supervision (Option D)
    'arrow_soft_temp': 2.0,         # Sharp boundaries
    'pitch_history_dropout': 0.0,   # Full context
    'coarse_arrow_ratio': 0.3,      # 30% coarse arrows
    'no_influence_ratio': 0.25,     # 25% no-influence arrows (model decides freely)
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_test",
    "save_every": 15,
    },
# Harmony-conditioned autoencoder (Tonnetz conditioning)
'autoenc_no_dtime_harmony_v1': {
    'model_type': 'autoencoder_no_dtime_harmony',
    'description': 'Autoencoder with Tonnetz harmony conditioning (decoder-only). Tester light model.',
    'train_log': '',
    'ckpt_file_name': './save_models/autoenc_no_dtime_harmony_v1_40_eps_533_steps_0.846_loss_0.7605_acc.pth',
    'seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,
    'heads': 32,
    'num_buttons': 12,
    # Loss weights
    'loss_recons': 1.0,
    'loss_margin': 0.1,
    'loss_deviate': 0.1,
    'loss_contour': 0.1,
    'loss_button_held': 0.0,
    'loss_norm_pos': 0.0,
    'loss_pitch_button': 0.0,
    'loss_button_concentration': 0.0,
    'loss_window_corr': 0.0,
    # Contour loss components
    'loss_contour_perc': 0.0,
    'loss_multi_step_perc': 1.0,
    'loss_interval_perc': 0.0,
    'loss_shape_perc': 0.0,
    # Dataset paths (harmony-augmented pickles)
    "dataset_train_path": "./Training-Data/giantmidi_full_harmony_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_harmony_test",
    # Training settings
    "save_every": 5,
    "batch_size": 8,
    },
# Harmony-conditioned autoencoder (Tonnetz conditioning)
'autoenc_just_harmony_v1b': {
    'model_type': 'autoencoder_just_harmony',
    'description': 'no harmony conditioning. With pitch augmentation, chord augmentation.',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048, 
    'num_layers': 4,
    'heads': 32,
    # Loss weights
    'loss_recons': 1.0,
    # Dataset paths (harmony-augmented pickles)
    "dataset_train_path": "./Training-Data/giantmidi_full_harmony_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_harmony_test",
    # Training settings
    "save_every": 10,
    "batch_size": 24,
    "num_workers": 10,
    },

'autoenc_no_dtime_harmony_v1': {
    'model_type': 'autoencoder_no_dtime_harmony',
    'description': ' with harmony conditioning and button guidance.',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048, 
    'num_layers': 4,
    'heads': 32,
    # Loss weights
    'loss_recons': 1.0,
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    "loss_multi_step_perc": 1.,
    # Dataset paths (harmony-augmented pickles)
    "dataset_train_path": "./Training-Data/giantmidi_full_harmony_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_harmony_test",
    # Training settings
    "save_every": 5,
    "batch_size": 24,
    "num_workers": 10,
    },

'AE_arrows_and_buttons_v1': {
    'model_type': 'AE_arrows_and_buttons',
    'description': ' with arrows and buttons guidance.',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048, 
    'num_layers': 4,
    'heads': 32,
    # Loss weights
    'loss_recons': 1.0,
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    'loss_arrow_consistency': 0.1,  # Arrow consistency loss
    'arrow_soft_temp': 2.0,         # Sharp boundaries
    'pitch_history_dropout': 0.0,   # Full context
    "loss_multi_step_perc": 1.,
    # Dataset paths (harmony-augmented pickles)
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_acc_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_acc_test",
    # Training settings
    "save_every": 5,
    "batch_size": 24,
    "num_workers": 10,
    },
'AE_arrows_and_buttons_v2': {
    'model_type': 'AE_arrows_and_buttons',
    'description': ' with arrows and buttons guidance. 8 buttons.',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 512,
    'num_buttons': 8,
    # Loss weights
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    'loss_button_held': 0.,
    "loss_multi_step_perc": 0.,
    "loss_contour_perc": 1., # original genie contour loss
    "loss_window_corr": 0.,
    "loss_recons": 1., # 1., original # Reconstruction loss
    'loss_arrow_consistency': 0.1,  # Arrow consistency loss
    'arrow_soft_temp': 2.0,         # Sharp boundaries
    'pitch_history_dropout': 0.0,   # Full context
    "loss_multi_step_perc": 1.,
    # Dataset paths (harmony-augmented pickles)
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_acc_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_acc_test",
    # Training settings
    "save_every": 5,
    "batch_size": 20,
    "num_workers": 8,
    },

'AE_arrows_and_buttons_light_v1': {
    'model_type': 'AE_arrows_and_buttons',
    'description': 'just reconstruction loss, light model',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 512,
    'emb_dim': 512, 
    'num_buttons': 8,
    # Loss weights
    'loss_margin': 0.0,
    'loss_contour': 0.0,
    'loss_deviate': 0.0,
    "loss_recons": 1., # 1., original # Reconstruction loss
    'loss_arrow_consistency': 0.0,  # Arrow consistency loss
    'arrow_soft_temp': 2.0,         # Sharp boundaries
    'pitch_history_dropout': 0.0,   # Full context
    # Dataset paths (harmony-augmented pickles)
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_acc_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_acc_test",
    # Training settings
    "save_every": 5,
    "batch_size": 24,
    "num_workers": 8,
    },
'AE_arrows_and_buttons_light_v2': {
    'model_type': 'AE_arrows_and_buttons',
    'description': ' recons+contour loss, light model',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 512,
    'emb_dim': 512, 
    'num_buttons': 8,
    # Loss weights
    'loss_margin': 0.0,
    'loss_contour': 0.1,
    'loss_deviate': 0.0,
    "loss_recons": 0.5, # 1., original # Reconstruction loss
    'loss_arrow_consistency': 0.0,  # Arrow consistency loss
    'arrow_soft_temp': 2.0,         # Sharp boundaries
    'pitch_history_dropout': 0.0,   # Full context
    # Dataset paths (harmony-augmented pickles)
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_acc_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_acc_test",
    # Training settings
    "save_every": 105, # just testing. No savings needed.
    "batch_size": 24,
    "num_workers": 8,
    },
'AE_arrows_and_buttons_light_v3': {
    'model_type': 'AE_arrows_and_buttons',
    'description': ' recons+contour+arrow consistency loss, light model',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 512,
    'emb_dim': 512, 
    'num_buttons': 8,
    # Loss weights
    'loss_margin': 0.0,
    'loss_contour': 0.1,
    'loss_deviate': 0.0,
    "loss_recons": 1.0, # 1., original # Reconstruction loss
    'loss_arrow_consistency': 0.1,  # Arrow consistency loss
    'arrow_soft_temp': 2.0,         # Sharp boundaries
    'pitch_history_dropout': 0.0,   # Full context
    # Dataset paths (harmony-augmented pickles)
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_acc_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_acc_test",
    # Training settings
    "save_every": 105, # just testing. No savings needed.
    "batch_size": 24,
    "num_workers": 8,
    },
'AE_arrows_and_buttons_light_v4': {
    'model_type': 'AE_arrows_and_buttons',
    'description': ' recons+contour+arrow consistency loss, light model',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 1024,
    'emb_dim': 2048, 
    'num_buttons': 8,
    # Loss weights
    'loss_margin': 0.0,
    'loss_contour': 0.1,
    'loss_deviate': 0.0,
    "loss_recons": 1.0, # 1., original # Reconstruction loss
    'loss_arrow_consistency': 0.1,  # Arrow consistency loss
    'arrow_soft_temp': 2.0,         # Sharp boundaries
    'pitch_history_dropout': 0.0,   # Full context
    # Dataset paths (harmony-augmented pickles)
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_acc_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_acc_test",
    # Training settings
    "save_every": 105, # just testing. No savings needed.
    "batch_size": 16,
    "num_workers": 8,
    },

'AE_arrows_and_buttons_simpler_v1': {
    'model_type': 'AE_arrows_and_buttons_simpler',
    'description': ' simpler model',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 512,
    'emb_dim': 512, 
    'num_buttons': 8,
    # Loss weights
    'loss_margin': 0.0,
    'loss_contour': 0.1,
    'loss_deviate': 0.0,
    "loss_recons": 1.0, # 1., original # Reconstruction loss
    'loss_arrow_consistency': 0.1,  # Arrow consistency loss
    'arrow_soft_temp': 2.0,         # Sharp boundaries
    'pitch_history_dropout': 0.0,   # Full context
    # Dataset paths (harmony-augmented pickles)
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_acc_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_acc_test",
    # Training settings
    "save_every": 105, # just testing. No savings needed.
    "batch_size": 24,
    "num_workers": 8,
    },
'no_dtime_good_reference_pretrain': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'full model, autoencoder, no encoder, no button loss, full dataset',
        'train_log': '2860_eps_20027_steps_0.13_loss_0.959_acc',
        'ckpt_file_name': './save_models/no_dtime_good_reference_pretrain_85_eps_344_steps_0.5602_loss_0.8237_acc.pth',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        # Training settings
        "save_every": 5, 
        "batch_size": 16,
        "num_workers": 8,
        "num_buttons": 24,
    },
'AE_no_conditioning_tester': {
        'model_type': 'AE_no_conditioning',
        'description': 'full model, autoencoder, no encoder, no button loss, full dataset',
        'train_log': '',
        'ckpt_file_name': '',
        'seq_len': 512,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        "dataset_train_path": "./Training-Data/giantmidi_full_melody_acc_train",
        "dataset_val_path": "./Training-Data/giantmidi_full_melody_acc_test",
        # Training settings
        "save_every": 10005, # just testing. No savings needed.
        "batch_size": 24,
        "num_workers": 10,
    },

'melody_arrow_v7_light': {
    'model_type': 'autoencoder_melody',
    'description': 'High accuracy attempt: dropout 10%, fine arrows only light model',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 512,
    'num_layers': 6,           # Increased depth
    'heads': 32,
    'loss_recons': 1.0,
    'loss_arrow_consistency': 0.1,  # Minimal arrow constraint
    'arrow_soft_temp': 1.0,         # Sharper boundaries
    'pitch_history_dropout': 0.1,   # 10% dropout (full context)
    'coarse_arrow_ratio': 0.0,      # Fine arrows only (easier task)
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_only_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_only_test",
    "save_every": 10005, # just testing. No savings needed.
    "batch_size": 24,
    "num_workers": 10,
    },
'AE_arrows_and_buttons_concatenated': {
    'model_type': 'AE_arrows_and_buttons_concatenated',
    'description': 'concatenated arrows and buttons model',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 1048,
    'pad_idx': 128,
    'emb_dim': 2028,
    'num_layers': 4,           # Increased depth
    'heads': 32,
    'loss_recons': 1.0,
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    'loss_arrow_consistency': 0.1,  # Minimal arrow constraint
    'arrow_soft_temp': 2.0,         # Sharper boundaries
    'pitch_history_dropout': 0.1,   # 10% dropout (full context)
    'coarse_arrow_ratio': 0.0,      # Fine arrows only (easier task)
    "dataset_train_path": "./Training-Data/giantmidi_full_accom_only_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_accom_only_test",
    "save_every": 10, # just testing. No savings needed.
    "batch_size": 8,
    "num_workers": 4,
    },
'AE_arrows_and_buttons_pretrained_v1': {
    'model_type': 'AE_arrows_and_buttons',
    'description': ' recons+contour+arrow consistency loss, full model, pretrained encoder',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_arrows_and_buttons_pretrained_v1_162_eps_652_steps_0.3209_loss_0.9013_acc.pth',
    'seq_len': 1024,
    'emb_dim': 2048, 
    'num_layers': 4,           # Increased depth
    'heads': 32,
    # Loss weights
    'loss_margin': 0.0,
    'loss_contour': 0.1,
    'loss_deviate': 0.0,
    "loss_recons": 1.0, # 1., original # Reconstruction loss
    'loss_arrow_consistency': 0.1,  # Arrow consistency loss
    'arrow_soft_temp': 2.0,         # Sharp boundaries
    'pitch_history_dropout': 0.0,   # Full context
    # Dataset paths (harmony-augmented pickles)
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_acc_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_acc_test",
    # Training settings
    "save_every": 3, 
    "batch_size": 16,
    "num_workers": 8,
    "num_buttons": 24,
    "unfreeze_encoder_after_n_epochs": 3000000, # never unfreeze
    },

'AE_mixed_vocab_v1': {
    'model_type': 'AE_mixed_vocab',
    'description': 'Mixed vocabulary: arrows (1-7) + buttons (8-19) in single key sequence',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_mixed_vocab_v1_70_eps_284_steps_1.2954_loss_0.7118_acc.pth',
    'seq_len': 1024,
    'emb_dim': 2048,
    'num_layers': 4,
    'heads': 32,
    'num_buttons': 12,  # Buttons will use indices 8-19
    'num_arrows': 7,
    # Loss weights
    'loss_recons': 1.0,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    'loss_arrow_consistency': 0.1,
    'contour_max_steps': 5,  # Multi-step contour loss lookback
    'pitch_history_dropout': 0.1,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_acc_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_acc_test",
    # Training settings
    "save_every": 5,
    "batch_size": 16,
    "num_workers": 8,
    "unfreeze_encoder_after_n_epochs": 3000000,  # never unfreeze (encoder pretrained)
    },
'AE_mixed_vocab_tester_v1': {
    'model_type': 'AE_mixed_vocab',
    'description': 'Mixed vocabulary: light model, smart initialization for buttons',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_mixed_vocab_tester_v1_135_eps_952_steps_1.4543_loss_0.7025_acc.pth',
    'seq_len': 512,
    'emb_dim': 512,
    'num_layers': 4,
    'heads': 32,
    'num_buttons': 12,  # Buttons will use indices 8-19
    'num_arrows': 7,
    # Loss weights
    'loss_recons': 1.0,
    'loss_contour': 0,  # Reduced (encoder-based, constant)
    'loss_deviate': 0,
    'loss_pred_contour': 2.0,  # NEW: trains decoder to follow button shape
    'loss_arrow_consistency': 0.1,
    'contour_max_steps': 5,  # Multi-step contour loss lookback
    'pitch_history_dropout': 0.3,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_acc_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_acc_test",
    # Training settings
    "save_every": 5,
    "batch_size": 16,
    "num_workers": 8,
    "unfreeze_encoder_after_n_epochs": 3000000,  # never unfreeze (encoder pretrained)
    },
'AE_mixed_vocab_v2': {
    'model_type': 'AE_mixed_vocab',
    'description': 'Mixed vocabulary: more contour loss + predicted contour',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_mixed_vocab_v2_70_eps_284_steps_1.8114_loss_0.7069_acc.pth',
    'seq_len': 1024,
    'emb_dim': 2048,
    'num_layers': 4,
    'heads': 32,
    'num_buttons': 12,  # Buttons will use indices 8-19
    'num_arrows': 7,
    # Loss weights
    'loss_recons': 1.0,
    'loss_contour': 0,  # Reduced (encoder-based, constant)
    'loss_deviate': 0,
    'loss_pred_contour': 2.0,  # NEW: trains decoder to follow button shape
    'loss_arrow_consistency': 0.1,
    'contour_max_steps': 5,  # Multi-step contour loss lookback
    'pitch_history_dropout': 0.3,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_melody_acc_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_melody_acc_test",
    # Training settings
    "save_every": 5,
    "batch_size": 16,
    "num_workers": 8,
    "unfreeze_encoder_after_n_epochs": 3000000,  # never unfreeze (encoder pretrained)
    },
'no_dtime_good_reference_pretrain_tester': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'full model, autoencoder, light model, to extract encoder weights',
        'train_log': '',
        'ckpt_file_name': './save_models/no_dtime_good_reference_pretrain_tester_45_eps_230_steps_1.844_loss_0.7385_acc.pth',
        'seq_len': 512,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        "dataset_train_path": "./Training-Data/giantmidi_full_accom_only_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_accom_only_test.pickle",
        # Training settings
        "save_every": 15, 
        "batch_size": 24,
        "num_workers": 10,
        "num_buttons": 12,
    },
'no_dtime_button_concentration_tester': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'light model, autoencoder, button concentration loss',
        'train_log': '',
        'ckpt_file_name': './save_models/no_dtime_button_concentration_tester_15_eps_96_steps_1.7993_loss_0.7272_acc.pth',
        'seq_len': 512,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'loss_button_concentration': 0.1,
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        # Training settings
        "save_every": 15, 
        "batch_size": 24,
        "num_workers": 10,
        "num_buttons": 12,
    },
'no_dtime_button_concentration_tester_v2': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'light model, autoencoder, button concentration loss 2.0',
        'train_log': '',
        'ckpt_file_name': './save_models/no_dtime_button_concentration_tester_v2_15_eps_96_steps_1.2784_loss_0.7177_acc.pth',
        'seq_len': 512,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'loss_button_concentration': 2.0,
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        # Training settings
        "save_every": 15, 
        "batch_size": 24,
        "num_workers": 10,
        "num_buttons": 12,
    },
'no_dtime_button_concentration_tester_v3': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'light model, autoencoder, button concentration extremes',
        'train_log': '',
        'ckpt_file_name': './save_models/no_dtime_button_concentration_tester_v3_30_eps_186_steps_1.7027_loss_0.7318_acc.pth',
        'seq_len': 512,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'loss_button_concentration': 1.,
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        # Training settings
        "save_every": 15, 
        "batch_size": 24,
        "num_workers": 10,
        "num_buttons": 12,
    },

'no_dtime_button_concentration_v1': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'full model, autoencoder, button concentration extremes',
        'train_log': '',
        'ckpt_file_name': './save_models/no_dtime_button_concentration_v1_4_eps_27_steps_1.0645_loss_0.6621_acc.pth',
        'seq_len': 1048,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'loss_button_concentration': 1.,
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        # Training settings
        "save_every": 2, 
        "batch_size": 16,
        "num_workers": 8,
        "num_buttons": 12,
    },

'D_Base_Joker_little_v1': {
        'model_type': 'D_Base_Joker',
        'description': 'Pitch-only causal decoder baseline; each joker press requests one pitch, with no timing, duration, button, style or harmony conditioning.',
        'train_log': '',
        'ckpt_file_name': './save_models/D_Base_Joker_little_v1_305_eps_1068246_steps_1.5186_loss_2.5752_val_loss_0.5694_acc.pth',
        'seq_len': 512,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'num_buttons': 1,  # Performance trigger only; never embedded by the model.
        'loss_recons': 1.0,
        'timing_enabled': False,
        'pitch_history_dropout': 0.0,
        'dataset_train_path': './Training-Data/giantmidi_full_train',
        'dataset_val_path': './Training-Data/giantmidi_full_test',
        # Training settings
        "save_every": 20,
        "batch_size": 16,
        "num_workers": 8,
    },
'Dec_no_conditioning_v1': {
        'model_type': 'D_base',
        'description': 'decoder only, no conditioning, full dataset',
        'train_log': '',
        'ckpt_file_name': './save_models/Dec_no_conditioning_v1_42_eps_172_steps_1.7524_loss_0.4802_acc.pth',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        # Training settings
        "save_every": 2, 
        "batch_size": 16,
        "num_workers": 8,
    },
'Dec_no_conditioning_tester_v1': {
        'model_type': 'D_base',
        'description': 'light model decoder only, no conditioning, full dataset',
        'train_log': '',
        'ckpt_file_name': '',
        'seq_len': 512,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        # Training settings
        "save_every": 2, 
        "batch_size": 16,
        "num_workers": 8,
    },
'AE_no_dtime_24_buttons': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'full model, autoencoder, light model, 24 buttons',
        'train_log': '',
        'ckpt_file_name': '',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        "dataset_train_path": "./Training-Data/giantmidi_full_accom_only_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_accom_only_test.pickle",
        # Training settings
        "save_every": 15, 
        "batch_size": 16,
        "num_workers": 8,
        "num_buttons": 24,
    },
'AE_no_dtime_4_buttons': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'full model, autoencoder, light model, 24 buttons',
        'train_log': '',
        'ckpt_file_name': '',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        "dataset_train_path": "./Training-Data/giantmidi_full_accom_only_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_accom_only_test.pickle",
        # Training settings
        "save_every": 15, 
        "batch_size": 16,
        "num_workers": 8,
        "num_buttons": 4,
    },
'AE_no_dtime_saturation_v1': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'full model, autoencoder, light model, 12 buttons',
        'train_log': '',
        'ckpt_file_name': './save_models/AE_no_dtime_saturation_v1_240_eps_964_steps_0.7869_loss_0.7435_acc.pth',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.0,
        'loss_deviate': 0.1,
        "loss_saturated_contour": 0.1, #0.1 # Saturated contour loss (allows button saturation at extremes)
        "loss_pitch_extreme_anchoring": 0.0, #0.01 # Anchors extreme pitches to extreme buttons
        "dataset_train_path": "./Training-Data/giantmidi_full_accom_only_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_accom_only_test.pickle",
        # Training settings
        "save_every": 15, 
        "batch_size": 16,
        "num_workers": 8,
        "num_buttons": 12,
    },
    'AE_no_dtime_saturation_tester_v1': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'light model, autoencoder, light model, 12 buttons',
        'train_log': '',
        'ckpt_file_name': '',
        'seq_len': 512,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.0,
        'loss_deviate': 0.1,
        "loss_saturated_contour": 0.1, #0.1 # Saturated contour loss (allows button saturation at extremes)
        "loss_pitch_extreme_anchoring": 0.0, #0.01 # Anchors extreme pitches to extreme buttons
        "dataset_train_path": "./Training-Data/giantmidi_full_accom_only_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_accom_only_test.pickle",
        # Training settings
        "save_every": 15, 
        "batch_size": 16,
        "num_workers": 8,
        "num_buttons": 12,
    },
   'AE_non_linear_compression_v1': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'light model, autoencoder, light model, 12 buttons',
        'train_log': '',
        'ckpt_file_name': './save_models/AE_non_linear_compression_v1_120_eps_484_steps_0.8579_loss_0.7218_acc.pth',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        "loss_nonlinear_compression": 0.1, #0.1 # Non-linear compression: more control in middle, less at extremes
        #"loss_saturated_contour": 0.0, #0.1 # Saturated contour loss (allows button saturation at extremes)
        "loss_pitch_extreme_anchoring": 0.0, #0.01 # Anchors extreme pitches to extreme buttons
        "dataset_train_path": "./Training-Data/giantmidi_full_accom_only_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_accom_only_test.pickle",
        # Training settings
        "save_every": 2, 
        "batch_size": 16,
        "num_workers": 8,
        "num_buttons": 18,
    },
   'AE_non_linear_compression_tester_v1': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'light model, autoencoder, 5-highest-button companded warp, 18 buttons',
        'train_log': '',
        'ckpt_file_name': './save_models/AE_non_linear_compression_tester_v1_20_eps_126_steps_2.6403_loss_0.8075_acc.pth',
        'seq_len': 512,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        "loss_nonlinear_compression": 0.1, #0.1 # Non-linear compression: more control in middle, less at extremes
        #"loss_saturated_contour": 0.0, #0.1 # Saturated contour loss (allows button saturation at extremes)
        "loss_pitch_extreme_anchoring": 0.0, #0.01 # Anchors extreme pitches to extreme buttons
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        # Training settings
        "save_every": 4, 
        "batch_size": 24,
        "num_workers": 10,
        "num_buttons": 18,
    },

   'AE_non_linear_compression_12but_tester_v1': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'light model, autoencoder, 5-highest-button companded warp, 12 buttons',
        'train_log': '',
        'ckpt_file_name': './save_models/AE_non_linear_compression_12but_tester_v1_28_eps_174_steps_1.5786_loss_0.732_acc.pth',
        'seq_len': 512,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        "loss_nonlinear_compression": 0.1, #0.1 # Non-linear compression: more control in middle, less at extremes
        #"loss_saturated_contour": 0.0, #0.1 # Saturated contour loss (allows button saturation at extremes)
        "loss_pitch_extreme_anchoring": 0.0, #0.01 # Anchors extreme pitches to extreme buttons
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        # Training settings
        "save_every": 4, 
        "batch_size": 24,
        "num_workers": 10,
        "num_buttons": 12,
    },
   'AE_non_linear_compression_6but_tester_v1': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'light model, autoencoder, 5-highest-button companded warp, 12 buttons',
        'train_log': '',
        'ckpt_file_name': './save_models/AE_non_linear_compression_12but_tester_v1_28_eps_174_steps_1.5786_loss_0.732_acc.pth',
        'seq_len': 512,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        "loss_nonlinear_compression": 0.1, #0.1 # Non-linear compression: more control in middle, less at extremes
        #"loss_saturated_contour": 0.0, #0.1 # Saturated contour loss (allows button saturation at extremes)
        "loss_pitch_extreme_anchoring": 0.0, #0.01 # Anchors extreme pitches to extreme buttons
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        # Training settings
        "save_every": 4, 
        "batch_size": 24,
        "num_workers": 10,
        "num_buttons": 6,
    },
    'AE_LSTM_behavior_tester_v1': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'light model, autoencoder, light model, 12 buttons',
        'train_log': '',
        'ckpt_file_name': './save_models/AE_LSTM_behavior_tester_v1_375_eps_2632_steps_1.3732_loss_0.6465_acc.pth',
        'seq_len': 512,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        "loss_contour_perc": 1., # 0.4, original genie # encourage button intervals to match piano note intervals (in direction, not magnitude, -1,+1)
        "loss_multi_step_perc": 0., # 0.3, original # considers relationships between the current note and multiple previous notes (in directions, not magnitude, -1,+1)
        'loss_deviate': 0.1,
        "loss_latent_velocity": 0.1, #0.1 # LSTM behavior loss
        "loss_drift": 0.1, #0.1 # LSTM behavior loss
        "dataset_train_path": "./Training-Data/giantmidi_full_accom_only_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_accom_only_test.pickle",
        # Training settings
        "save_every": 15, 
        "batch_size": 16,
        "num_workers": 8,
        "num_buttons": 12,
    },
    'good_ref_127buttons_tester': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'full model, autoencoder 127 butttons',
        'train_log': '',
        'ckpt_file_name': './save_models/good_ref_127buttons_tester_15_eps_96_steps_3.6484_loss_0.9473_acc.pth',
        'seq_len': 512,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'dataset': 'full',
        "num_buttons": 127,
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        "save_every": 15, 
        "batch_size": 24,
        "num_workers": 10,
        },
    'good_ref_5buttons_tester': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'full model, autoencoder 5 butttons',
        'train_log': '',
        'ckpt_file_name': './save_models/good_ref_5buttons_tester_90_eps_546_steps_1.3976_loss_0.6243_acc.pth',
        'seq_len': 512,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'dataset': 'full',
        "num_buttons":5,
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        "save_every": 15, 
        "batch_size": 24,
        "num_workers": 10,
        },
    'good_ref_5buttons_UPF': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'full model, autoencoder 5 butttons',
        'train_log': '',
        'ckpt_file_name': '',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'dataset': 'full',
        "num_buttons":5,
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        # Training settings
        "save_every": 5, 
        "batch_size": 1,
        "num_workers": 1,
        },
    'good_ref_5buttons': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'full model, autoencoder 5 butttons',
        'train_log': '',
        'ckpt_file_name': './save_models/good_ref_5buttons_25_eps_104_steps_1.3811_loss_0.5778_acc.pth',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'dataset': 'full',
        "num_buttons":5,
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        # Training settings
        "save_every": 5, 
        "batch_size": 16,
        "num_workers": 8,
        },
    'anticipation_5buttons': {
        'model_type': 'AE_antic',
        'description': 'Piano Genie with anticipation for user-injected MIDI notes. Same arch as good_ref_5buttons but decoder has antic_pitch_emb + mode_emb.',
        'train_log': '',
        'ckpt_file_name': '',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'num_buttons': 5,
        # Anticipation parameters
        'anticipation_delta': 4,
        'anticipation_rate': 0.15,
        'ar_prob': 0.5,
        'random_prob': 0.25,
        'anticipation_min_span': 5,
        'anticipation_max_span': 20,
        # Loss weights
        'loss_recons': 1.0,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        # Dataset (same as good_ref_5buttons)
        'dataset': 'full',
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        # Training settings
        "save_every": 5,
        "batch_size": 16,
        "num_workers": 8,
        },
    'anticipation_tester_v1': {
        'model_type': 'AE_antic',
        'description': 'Light tester for anticipation model.',
        'train_log': '',
        'ckpt_file_name': './save_models/anticipation_tester_v1_145_eps_2592_steps_0.8195_loss_0.8071_acc.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'num_buttons': 19,
        # Anticipation parameters
        'anticipation_delta': 4,
        'anticipation_rate': 0.15,
        'ar_prob': 0.5, # probability of using AR mode, no anticipation
        'random_prob': 0.25, # probability of individual tokens being controls
        'anticipation_min_span': 5,
        'anticipation_max_span': 20,
        # Loss weights
        'loss_recons': 1.0,
        'loss_margin': 0.1,
        'loss_contour': 0.3,
        'loss_deviate': 0.2,
        # Dataset
        'dataset': 'full',
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        # Training settings
        "save_every": 5,
        "batch_size": 16,
        "num_workers": 8,
        },
    'anticipation_tester_v2': {
        'model_type': 'AE_antic',
        'description': 'Only span anticipation. delta=12, reinforce contour and deviate loss',
        'train_log': '',
        'ckpt_file_name': './save_models/anticipation_tester_v2_5_eps_1792_steps_2.6901_loss_0.8691_acc.pth',
        'seq_len': 256,
        'pad_idx': 128,
        'emb_dim': 512,
        'num_layers': 4,
        'heads': 32,
        'num_buttons': 19,
        # Anticipation parameters
        'anticipation_delta': 12,
        'anticipation_rate': 0.15,
        'ar_prob': 0.5,
        'random_prob': 0.,
        'anticipation_min_span': 5,
        'anticipation_max_span': 50,
        # Loss weights
        'loss_recons': 1.0,
        'loss_margin': 0.1,
        'loss_contour': 0.3,
        'loss_deviate': 0.2,
        # Dataset
        'dataset': 'full',
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        # Training settings
        "save_every": 5,
        "batch_size": 16,
        "num_workers": 8,
        },
    'anticipation_v1': {
        'model_type': 'AE_antic',
        'description': 'Light tester for anticipation model.',
        'train_log': '',
        'ckpt_file_name': './save_models/anticipation_v1_14_eps_496_steps_0.7573_loss_0.8945_acc.pth',
        'seq_len': 512,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'num_buttons': 19,
        # Anticipation parameters
        'anticipation_delta': 4,
        'anticipation_rate': 0.15,
        'ar_prob': 0.5,
        'random_prob': 0.25,
        'anticipation_min_span': 5,
        'anticipation_max_span': 20,
        # Loss weights
        'loss_recons': 1.0,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        # Dataset
        'dataset': 'full',
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        # Training settings
        "save_every": 1,
        "batch_size": 8,
        "num_workers": 8,
        },
    'good_ref_88buttons': {
        'model_type': 'autoencoder_no_dtime',
        'description': 'full model, autoencoder 127 butttons',
        'train_log': '',
        'ckpt_file_name': './save_models/good_ref_88buttons_120_eps_484_steps_0.7065_loss_0.9663_acc.pth',
        'seq_len': 1024,
        'pad_idx': 128,
        'emb_dim': 2048,
        'num_layers': 4,
        'heads': 32,
        'loss_margin': 0.1,
        'loss_contour': 0.1,
        'loss_deviate': 0.1,
        'dataset': 'full',
        "num_buttons": 88,
        "dataset_train_path": "./Training-Data/giantmidi_full_train.pickle",
        "dataset_val_path": "./Training-Data/giantmidi_full_test.pickle",
        # Training settings
        "save_every": 5, 
        "batch_size": 16,
        "num_workers": 8,
        },
# Dual-conditioned autoencoder: melodic shape buttons + harmony movement with exponential decay
'AE_dual_v1': {
    'model_type': 'autoencoder_no_dtime_dual',
    'description': 'Dual conditioning: melodic shape buttons + harmony movement events with exponential decay. Full model.',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,
    'heads': 32,
    'num_buttons': 12,
    'num_harmony_movements': 8,  # 0=STAY, 1=TENSION, 2=STABILIZE, 3=COLORIZE, ...
    'harmony_span_dropout': 0.6, # Drop 60% of harmony spans during training
    'harmony_decay_residual': 0.05, # Target residual at span end (5%)
    # Loss weights
    #'loss_recons': 1.0,
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths (harmony-movement-augmented pickles)
    "dataset_train_path": "./Training-Data/giantmidi_full_harmony_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_harmony_test",
    # Training settings
    "save_every": 5,
    "batch_size": 16,
    "num_workers": 8,
    },
'AE_dual_tester_v4': {
    'model_type': 'autoencoder_no_dtime_dual',
    'description': '0.0 dropout, concatenation instead of addition, variable decay rate' ,
    'train_log': '',
    'ckpt_file_name': './save_models/AE_dual_tester_v4_75_eps_380_steps_1.6323_loss_0.7606_acc.pth',
    'seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 512,
    'num_layers': 4,
    'heads': 32,
    'num_buttons': 12,
    'num_harmony_movements': 8,
    'harmony_span_dropout': 0.0,
    'harmony_decay_residual': 0.05,
    # Loss weights
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_harmony_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_harmony_test",
    # Training settings
    "save_every": 15,
    "batch_size": 24,
    "num_workers": 10,
    },
# Style-conditioned autoencoder: buttons + cross-attention to style reference
'AE_style_tester': {
    'model_type': 'AE_style',
    'description': 'Style-conditioned: buttons + cross-attention to a style reference MIDI sequence',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_style_tester_30_eps_434_steps_0.5793_loss_0.8586_acc.pth',
    'seq_len': 512,
    'style_seq_len': 256,
    'pad_idx': 128,
    'emb_dim': 512,
    'num_layers': 4,
    'style_encoder_depth': 2,
    'heads': 32,
    'num_buttons': 19,
    # Loss weights
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_test",
    # Training settings
    "save_every": 5,
    "batch_size": 16,
    "num_workers": 0,
    },
'AE_style_tester_v2': {
    'model_type': 'AE_style',
    'description': 'more style context window',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_style_tester_v2_150_eps_1057_steps_0.6277_loss_0.8724_acc.pth',
    'seq_len': 512,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 512,
    'num_layers': 4,
    'style_encoder_depth': 2,
    'heads': 32,
    'num_buttons': 19,
    # Loss weights
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_test",
    # Training settings
    "save_every": 1,
    "batch_size": 16,
    "num_workers": 0,
    },

# Style-conditioned autoencoder: buttons + cross-attention to style reference
'AE_style_v1': {
    'model_type': 'AE_style_joker',
    'description': 'Style-conditioned: 19 buttons + joker button + cross-attention',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_style_v1_0_eps_1092_steps_0.773_loss_0.7658_acc.pth',
    'seq_len': 512,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,
    'style_encoder_depth': 4,
    'heads': 32,
    'num_buttons': 19,
    # Loss weights
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_test",
    # Training settings
    "save_every": 5,
    "batch_size": 8,
    "num_workers": 2,
    },
'AE_style_v2': {
    'model_type': 'AE_style',
    'description': 'Style-conditioned: no joker, less seq_len, more style_seq_len, more deviate',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_style_v2_10_eps_1021_steps_0.8402_loss_0.7314_acc.pth',
    'seq_len': 256,
    'style_seq_len': 512, 
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,
    'style_encoder_depth': 4,
    'heads': 32,
    'num_buttons': 19,
    # Loss weights
    'loss_margin': 0.1,
    'loss_contour': 0.2,
    'loss_deviate': 0.2,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_test",
    # Training settings
    "save_every": 5,
    "batch_size": 8,
    "num_workers": 0,
    },
'AE_style_jokerParam_tester_v1': {
    'model_type': 'AE_style_jokerParam',
    'description': 'Style-conditioned 19-button model with a learnable zero-init joker parameter; all notes are joker-eligible. Tester model.',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_style_jokerParam_tester_v1_40_eps_287_steps_0.989_loss_0.739_val_loss_0.7311_acc.pth',
    'init_from_ckpt': './save_models/AE_style_tester_v2_150_eps_1057_steps_0.6277_loss_0.8724_acc.pth',
    'seq_len': 512,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 512,
    'num_layers': 4,
    'style_encoder_depth': 2,
    'heads': 32,
    'num_buttons': 19,
    'joker_ratio': 0.25,
    # First adapt only the zero-init joker parameter, then jointly fine-tune.
    'joker_param_warmup_epochs': 1,
    'base_lr_multiplier': 0.1,
    'joker_lr_multiplier': 1.0,
    # Preserve AE_style_v2 loss balance.
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.2,
    # Same collapsed full-polyphonic stream as AE_style_v2.
    "dataset_train_path": "./Training-Data/giantmidi_full_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_test",
   "save_every": 5,
    "batch_size": 16,
    "num_workers": 0,
    },
'AE_style_jokerParam_tester_v2': {
    'model_type': 'AE_style_jokerParam',
    'description': 'Style-conditioned 19-button model with a learnable zero-init joker parameter; training with longer joker sequences',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_style_jokerParam_tester_v2_10_eps_4697_steps_1.1264_loss_0.9737_val_loss_0.8672_acc.pth',
    'init_from_ckpt': './save_models/AE_style_tester_v2_150_eps_1057_steps_0.6277_loss_0.8724_acc.pth',
    'seq_len': 512,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 512,
    'num_layers': 4,
    'style_encoder_depth': 2,
    'heads': 32,
    'num_buttons': 19,
    'joker_ratio': 0.25,
    # First adapt only the zero-init joker parameter, then jointly fine-tune.
    'joker_param_warmup_epochs': 1,
    'base_lr_multiplier': 0.1,
    'joker_lr_multiplier': 1.0,
    # Preserve AE_style_v2 loss balance.
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.2,
    # Same collapsed full-polyphonic stream as AE_style_v2.
    "dataset_train_path": "./Training-Data/giantmidi_full_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_test",
   "save_every": 1,
    "batch_size": 16,
    "num_workers": 8,
    },
'AE_style_jokerParam_v1': {
    'model_type': 'AE_style_jokerParam',
    'description': 'Style-conditioned 19-button model with a learnable zero-init joker parameter; all notes are joker-eligible.',
    'train_log': '',
    # Epoch-25 .pth is truncated (no ZIP central directory); torch.load fails.
    'ckpt_file_name': './save_models/AE_style_jokerParam_v1_5_eps_351_steps_0.8643_loss_1.1163_val_loss_0.7578_acc.pth',
    # State-dict-compatible warm start. Rotary positions allow 256 -> 512
    # without changing any learned tensor shape.
    'init_from_ckpt': './save_models/AE_style_v2_20_eps_567_steps_0.6873_loss_0.7982_acc.pth',
    'seq_len': 512,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,
    'style_encoder_depth': 4,
    'heads': 32,
    'num_buttons': 19,
    'joker_ratio': 0.25,
    # First adapt only the zero-init joker parameter, then jointly fine-tune.
    'joker_param_warmup_epochs': 1,
    'base_lr_multiplier': 0.1,
    'joker_lr_multiplier': 1.0,
    # Preserve AE_style_v2 loss balance.
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.2,
    # Same collapsed full-polyphonic stream as AE_style_v2.
    "dataset_train_path": "./Training-Data/giantmidi_full_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_test",
    "save_every": 5,
    "batch_size": 12,
    "num_workers": 4,
    },
'AE_style_jokerParam_v2': {
    'model_type': 'AE_style_jokerParam',
    'description': 'Style-conditioned 19-button model with a learnable zero-init joker parameter; all notes are joker-eligible; longer joker sequences.',
    'train_log': '',
    # Epoch-25 .pth is truncated (no ZIP central directory); torch.load fails.
    'ckpt_file_name': './save_models/',
    # State-dict-compatible warm start. Rotary positions allow 256 -> 512
    # without changing any learned tensor shape.
    'init_from_ckpt': './save_models/AE_style_v2_20_eps_567_steps_0.6873_loss_0.7982_acc.pth',
    'seq_len': 512,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,
    'style_encoder_depth': 4,
    'heads': 32,
    'num_buttons': 19,
    'joker_ratio': 0.25,
    # First adapt only the zero-init joker parameter, then jointly fine-tune.
    'joker_param_warmup_epochs': 1,
    'base_lr_multiplier': 0.1,
    'joker_lr_multiplier': 1.0,
    # Preserve AE_style_v2 loss balance.
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.2,
    # Same collapsed full-polyphonic stream as AE_style_v2.
    "dataset_train_path": "./Training-Data/giantmidi_full_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_test",
    "save_every": 5,
    "batch_size": 12,
    "num_workers": 4,
    },
'AE_style_harm_v1': {
    'model_type': 'AE_style_harm',
    'description': 'Style + button + harmony movement (AdaLN-Zero FiLM, hidden chord planner). Resumable from AE_style_v2.',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_style_harm_v1_10_eps_780_steps_1.392_loss_0.9414_acc.pth',
    # Optional warm-start: path to an AE_style_v1 checkpoint. Loaded strict=False
    # so the zero-initialised harmony/planner/aux params start as identity and the
    # model reproduces the base style model until harmony training kicks in.
    'init_from_ckpt': './save_models/AE_style_v1_0_eps_1092_steps_0.773_loss_0.7658_acc.pth',
    'seq_len': 512,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,
    'style_encoder_depth': 4,
    'heads': 32,
    'num_buttons': 19,
    # Harmony conditioning (stage 2)
    'harm_cond_dim': 256,
    'harm_film_start_frac': 0.5,   # modulate the upper half of decoder blocks
    # FiLM stabilisation (fix for the non-neutral-chord modulation blow-up):
    'harm_film_scale_limit': 0.5,  # Rec 1: bound |scale| (tanh*limit) per element
    'harm_film_shift_limit': 0.5,  # Rec 1: bound |shift| (tanh*limit) per element
    'loss_film_reg': 0.01,         # Rec 2: penalty on mean squared FiLM modulation
    'planner_dim': 256,
    'planner_depth': 2,
    'planner_heads': 8,
    'harmony_drop_prob': 0.3,      # train the unconditional branch (CFG / release)
    'joker_prob': 0.1,             # "move now, model decides which"
    'loss_chord_plan': 0.5,        # hidden chord planner supervision
    'loss_aux_chord': 0.5,         # decoder-hidden chord-factor supervision
    # Stage 3: movement-constrained planner sampling + soft PC-bias
    'movement_clf_dim': 128,
    'loss_move_recover': 0.5,      # learn chord-transition -> movement compatibility
    'pc_bias_weight': 0.0,         # inference soft pitch-class logit bias (0 = off)
    # Loss weights (style/button, inherited from AE_style)
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths (regenerate with midis2pickles.py harmony output)
    "dataset_train_path": "./Training-Data/giantmidi_full_harmony_labels_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_harmony_labels_test",
    # Training settings
    "save_every": 1,
    "batch_size": 4,
    "num_workers": 0,
    },
'AE_style_harm_tester_v1': {
    'model_type': 'AE_style_harm',
    'description': 'Style + button + harmony movement (AdaLN-Zero FiLM, hidden chord planner). Resumable from AE_style_v2.',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_style_harm_tester_v1_17_eps_144_steps_2.0324_loss_1.7237_val_loss_0.7767_acc.pth',
    # Optional warm-start: path to an AE_style_v2 checkpoint. Loaded strict=False
    # so the zero-initialised harmony/planner/aux params start as identity and the
    # model reproduces the base style model until harmony training kicks in.
    'init_from_ckpt': './save_models/AE_style_tester_v2_5_eps_294_steps_0.6602_loss_0.7962_acc.pth',
    'seq_len': 512,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 512,
    'num_layers': 4,
    'style_encoder_depth': 2,
    'heads': 32,
    'num_buttons': 19,
    # Harmony conditioning (stage 2)
    'harm_cond_dim': 256,
    'harm_film_start_frac': 0.5,   # modulate the upper half of decoder blocks
    # FiLM stabilisation (fix for the non-neutral-chord modulation blow-up):
    'harm_film_scale_limit': 0.5,  # Rec 1: bound |scale| (tanh*limit) per element
    'harm_film_shift_limit': 0.5,  # Rec 1: bound |shift| (tanh*limit) per element
    'loss_film_reg': 0.01,         # Rec 2: penalty on mean squared FiLM modulation
    'planner_dim': 256,
    'planner_depth': 2,
    'planner_heads': 8,
    'harmony_drop_prob': 0.3,      # train the unconditional branch (CFG / release)
    'joker_prob': 0.1,             # "move now, model decides which"
    'loss_chord_plan': 0.5,        # hidden chord planner supervision
    'loss_aux_chord': 0.5,         # decoder-hidden chord-factor supervision
    # Stage 3: movement-constrained planner sampling + soft PC-bias
    'movement_clf_dim': 128,
    'loss_move_recover': 0.5,      # learn chord-transition -> movement compatibility
    'pc_bias_weight': 0.0,         # inference soft pitch-class logit bias (0 = off)
    # Loss weights (style/button, inherited from AE_style)
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths (regenerate with midis2pickles.py harmony output)
    "dataset_train_path": "./Training-Data/giantmidi_full_harmony_labels_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_harmony_labels_test",
    # Training settings
    "save_every": 1,
    "batch_size": 16,
    "num_workers": 0,
    },
'AE_style_tensions_v1': {
    'model_type': 'AE_style_tensions',
    'description': 'Style + button + continuous tonal-tension (TIV/TIS) AdaLN-Zero FiLM. Self-supervised tension from pitch; resumable from AE_style_v1.',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_style_tensions_v1_0_eps_0_steps_0.0_loss_0.0_acc.pth',
    # Optional warm-start from a base AE_style checkpoint (strict=False): the
    # zero-initialised tension FiLM / aux head start as identity, so the
    # warm-started model reproduces the base style+button model exactly.
    'init_from_ckpt': './save_models/AE_style_v1_0_eps_1092_steps_0.773_loss_0.7658_acc.pth',
    'seq_len': 512,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,
    'style_encoder_depth': 4,
    'heads': 32,
    'num_buttons': 19,
    # Tension conditioning
    'harm_cond_dim': 256,
    'harm_film_start_frac': 0.5,   # modulate the upper half of decoder blocks
    'harm_film_scale_limit': 0.5,  # bound |scale| (tanh*limit) per element
    'harm_film_shift_limit': 0.5,  # bound |shift| (tanh*limit) per element
    'loss_film_reg': 0.01,         # penalty on mean squared FiLM modulation
    'tension_drop_prob': 0.0,      # OFF: the dataset now samples per-position intensity
    'tension_cond_horizon': 12,    # future-aggregate conditioning window (notes, leak-free)
    'loss_aux_tension': 0.2,       # future-tension planning auxiliary (masked tail, block-weighted)
    'pc_bias_weight': 0.0,         # inference soft pitch-class logit bias (0 = off)
    # Tonal-tension feature extraction (tension_extractor.py)
    'tension_short_window': 8,     # local-sonority TIV window (notes)
    'tension_key_alpha': 2.0,      # gain of the per-note key-correlation likelihood
    'tension_trans_alpha': 100.0,  # circle-of-fifths ring transition ratio (HMM, per-note)
    'tension_key_theta': 3.0,      # hysteretic key-decision margin (inference display)
    'tension_tau_low': 8.0,        # leaky-integrator decay [s] at the bass end
    'tension_tau_high': 3.0,       # leaky-integrator decay [s] at the treble end
    'tension_profiles': 'genie',   # tuned Temperley/Sapp variant (see tension_extractor)
    'tension_bass_weight': 2.0,    # bass-register weight in the key evidence
    'tension_cadence_gap': 1.0,    # inter-onset gap [s] marking a phrase-final note
    'tension_cadence_boost': 2.0,  # evidence boost for phrase-final (cadence) notes
    # Loss weights (style/button, inherited from AE_style)
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths (plain pitch pickles; tension is derived self-supervised)
    "dataset_train_path": "./Training-Data/giantmidi_full_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_test",
    # Training settings
    "save_every": 1,
    "batch_size": 4,
    "num_workers": 0,
    },
'AE_style_tensions_tester_v1': {
    'model_type': 'AE_style_tensions',
    'description': 'Small tester for the tonal-tension FiLM model. Resumable from AE_style_tester_v2.',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_style_tensions_tester_v1_32_eps_231_steps_0.2656_loss_0.7377_val_loss_0.9564_acc.pth',
    'init_from_ckpt': './save_models/AE_style_tester_v2_5_eps_294_steps_0.6602_loss_0.7962_acc.pth',
    'seq_len': 512,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 512,
    'num_layers': 4,
    'style_encoder_depth': 2,
    'heads': 32,
    'num_buttons': 19,
    # Tension conditioning
    'harm_cond_dim': 256,
    'harm_film_start_frac': 0.5,
    'harm_film_scale_limit': 0.5,
    'harm_film_shift_limit': 0.5,
    'loss_film_reg': 0.01,
    'tension_drop_prob': 0.0,      # OFF: dataset samples per-position intensity
    'tension_cond_horizon': 12,    # future-aggregate conditioning window (notes)
    'loss_aux_tension': 0.2,       # future-tension planning auxiliary (masked tail, block-weighted)
    'pc_bias_weight': 0.0,
    # Tonal-tension feature extraction (tension_extractor.py)
    'tension_short_window': 8,     # local-sonority TIV window (notes)
    'tension_key_alpha': 2.0,      # gain of the per-note key-correlation likelihood
    'tension_trans_alpha': 100.0,  # circle-of-fifths ring transition ratio (HMM, per-note)
    'tension_key_theta': 3.0,      # hysteretic key-decision margin (inference display)
    'tension_tau_low': 8.0,        # leaky-integrator decay [s] at the bass end
    'tension_tau_high': 3.0,       # leaky-integrator decay [s] at the treble end
    'tension_profiles': 'genie',   # tuned Temperley/Sapp variant (see tension_extractor)
    'tension_bass_weight': 2.0,    # bass-register weight in the key evidence
    'tension_cadence_gap': 1.0,    # inter-onset gap [s] marking a phrase-final note
    'tension_cadence_boost': 2.0,  # evidence boost for phrase-final (cadence) notes
    # Loss weights (style/button)
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_test",
    # Training settings
    "save_every": 1,
    "batch_size": 16,
    "num_workers": 0,
    },
'AE_style_move_v1': {
    'model_type': 'AE_style_move',
    'description': 'Style + button + BINARY move-flag AdaLN-Zero FiLM ("move now, model decides which"). Boundary positions only — no chord factors, no planner. Resumable from AE_style_v2.',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_style_move_v1_0_eps_0_steps_0.0_loss_0.0_acc.pth',
    # Warm-start from the base AE_style_v2 checkpoint (strict=False): the
    # zero-initialised move FiLM starts as identity, so the warm-started model
    # reproduces the base style+button model exactly.
    'init_from_ckpt': './save_models/AE_style_tester_v2_5_eps_294_steps_0.6602_loss_0.7962_acc.pth',
    'seq_len': 256,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,
    'style_encoder_depth': 4,
    'heads': 32,
    'num_buttons': 19,
    # Move-flag conditioning
    'harm_cond_dim': 256,
    'harm_film_start_frac': 0.5,   # modulate the upper half of decoder blocks
    'harm_film_scale_limit': 0.5,  # bound |scale| (tanh*limit) per element
    'harm_film_shift_limit': 0.5,  # bound |shift| (tanh*limit) per element
    'loss_film_reg': 0.01,         # penalty on mean squared FiLM modulation
    'harmony_drop_prob': 0.3,      # train the unconditional branch (CFG / release)
    'move_binary': True,           # dataset: binarize ch-3 boundaries into move_flag
    'move_flag_span': 8,           # notes of "transition happening" after a boundary
    'pc_bias_weight': 0.0,         # inference soft pitch-class logit bias (0 = off)
    # Loss weights (style/button, inherited from AE_style)
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths (harmony-labelled pickles: only the ch-3 boundary POSITIONS are used)
    "dataset_train_path": "./Training-Data/giantmidi_full_harmony_labels_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_harmony_labels_test",
    # Training settings
    "save_every": 1,
    "batch_size": 8,
    "num_workers": 0,
    },
'AE_style_move_tester_v1': {
    'model_type': 'AE_style_move',
    'description': 'Small tester for the binary move-flag FiLM model. Resumable from AE_style_tester_v2.',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_style_move_tester_v1_1_eps_16_steps_0.7978_loss_0.6807_val_loss_0.765_acc.pth',
    'init_from_ckpt': './save_models/AE_style_tester_v2_5_eps_294_steps_0.6602_loss_0.7962_acc.pth',
    'seq_len': 512,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 512,
    'num_layers': 4,
    'style_encoder_depth': 2,
    'heads': 32,
    'num_buttons': 19,
    # Move-flag conditioning
    'harm_cond_dim': 256,
    'harm_film_start_frac': 0.5,
    'harm_film_scale_limit': 0.5,
    'harm_film_shift_limit': 0.5,
    'loss_film_reg': 0.01,
    'harmony_drop_prob': 0.3,
    'move_binary': True,
    'move_flag_span': 8,
    'pc_bias_weight': 0.0,
    # Loss weights (style/button)
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths (harmony-labelled pickles)
    "dataset_train_path": "./Training-Data/giantmidi_full_harmony_labels_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_harmony_labels_test",
    # Training settings
    "save_every": 1,
    "batch_size": 16,
    "num_workers": 0,
    },
'AE_style_chords_v1': {
    'model_type': 'AE_style_chords',
    'description': 'Style + button + SOUNDING-CHORD AdaLN-Zero FiLM (channel-4 chroma + bass only). A simpler AE_style_harm: no chord factors, no planner, no aux heads. Anticipation-jitter augmented. Resumable from AE_style_v2.',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_style_chords_v1_0_eps_0_steps_0.0_loss_0.0_acc.pth',
    # Warm-start from the base AE_style_v2 checkpoint (strict=False): the
    # zero-initialised chord FiLM starts as identity, so the warm-started model
    # reproduces the base style+button model exactly.
    'init_from_ckpt': './save_models/AE_style_tester_v2_5_eps_294_steps_0.6602_loss_0.7962_acc.pth',
    'seq_len': 256,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,
    'style_encoder_depth': 4,
    'heads': 32,
    'num_buttons': 19,
    # Chord conditioning
    'harm_cond_dim': 256,
    'harm_film_start_frac': 0.5,   # modulate the upper half of decoder blocks
    'harm_film_scale_limit': 0.5,  # bound |scale| (tanh*limit) per element
    'harm_film_shift_limit': 0.5,  # bound |shift| (tanh*limit) per element
    'loss_film_reg': 0.01,         # penalty on mean squared FiLM modulation
    'harmony_drop_prob': 0.3,      # train the unconditional branch (CFG / release)
    'pc_bias_weight': 0.0,         # inference soft pitch-class logit bias (0 = off)
    # Anticipation jitter (dataset augmentation): shift each chord-span onset
    # earlier so the chord "arrives" before the notes it labels (models the user
    # pressing before wanting to hear the effect; also prevents overfitting to
    # exact boundaries). Training-only, re-randomised per draw.
    'chords_jitter': True,
    'chords_jitter_mode': 'ms',    # 'ms' | 'fraction'
    'chords_jitter_ms_min': 100.0,
    'chords_jitter_ms_max': 500.0,
    'chords_jitter_frac_min': 0.10,
    'chords_jitter_frac_max': 0.25,
    # Loss weights (style/button, inherited from AE_style)
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths (harmony-labelled pickles: only the channel-4 chord tones are used)
    "dataset_train_path": "./Training-Data/giantmidi_full_harmony_labels_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_harmony_labels_test",
    # Training settings
    "save_every": 1,
    "batch_size": 8,
    "num_workers": 0,
    },
'AE_style_chords_tester_v1': {
    'model_type': 'AE_style_chords',
    'description': 'Small tester for the sounding-chord FiLM model (channel-4 chroma + bass). Resumable from AE_style_tester_v2.',
    'train_log': '',
    'ckpt_file_name': '',
    'init_from_ckpt': './save_models/AE_style_tester_v2_5_eps_294_steps_0.6602_loss_0.7962_acc.pth',
    'seq_len': 512,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 512,
    'num_layers': 4,
    'style_encoder_depth': 2,
    'heads': 32,
    'num_buttons': 19,
    # Chord conditioning
    'harm_cond_dim': 256,
    'harm_film_start_frac': 0.5,
    'harm_film_scale_limit': 0.5,
    'harm_film_shift_limit': 0.5,
    'loss_film_reg': 0.01,
    'harmony_drop_prob': 0.3,
    'pc_bias_weight': 0.0,
    # Anticipation jitter (dataset augmentation)
    'chords_jitter': True,
    'chords_jitter_mode': 'ms',
    'chords_jitter_ms_min': 100.0,
    'chords_jitter_ms_max': 500.0,
    'chords_jitter_frac_min': 0.10,
    'chords_jitter_frac_max': 0.25,
    # Loss weights (style/button)
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths (harmony-labelled pickles)
    "dataset_train_path": "./Training-Data/giantmidi_full_roman_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_roman_test",
    # Training settings
    "save_every": 1,
    "batch_size": 16,
    "num_workers": 0,
    },
'AE_style_roman_v1': {
    'model_type': 'AE_style_roman',
    'description': 'Style + button + ROMAN-MOVEMENT AdaLN-Zero FiLM: 5 harmony movements (STABLE/TENSION/RESOLVE/MODULATE/COLOR) + NULL, reduced from roman-numeral labels per chord transition. A variation of AE_style_chords (discrete movement embedding instead of chroma+bass). Minimal cut: no aux heads / NULL-span sampling yet. Resumable from AE_style_v2.',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_style_roman_v1_0_eps_0_steps_0.0_loss_0.0_acc.pth',
    # Warm-start from the base AE_style_v2 checkpoint (strict=False): the
    # zero-initialised roman-movement FiLM starts as identity, so the warm-started
    # model reproduces the base style+button model exactly.
    'init_from_ckpt': './save_models/AE_style_tester_v2_5_eps_294_steps_0.6602_loss_0.7962_acc.pth',
    'seq_len': 256,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,
    'style_encoder_depth': 4,
    'heads': 32,
    'num_buttons': 19,
    # Roman-movement conditioning
    'harm_cond_dim': 256,
    'harm_film_start_frac': 0.5,   # modulate the upper half of decoder blocks
    'harm_film_scale_limit': 0.5,  # bound |scale| (tanh*limit) per element
    'harm_film_shift_limit': 0.5,  # bound |shift| (tanh*limit) per element
    'loss_film_reg': 0.01,         # penalty on mean squared FiLM modulation
    'harmony_drop_prob': 0.3,      # train the unconditional branch (CFG / release)
    'pc_bias_weight': 0.0,         # inference soft pitch-class logit bias (0 = off)
    # Anticipation jitter operates on chroma/bass (unused by the movement
    # conditioner); roman-onset jitter is a follow-on, so keep it off here.
    'chords_jitter': False,
    # Loss weights (style/button, inherited from AE_style)
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths (roman-movement pickles: channel-122 movement + channel-4 tones)
    "dataset_train_path": "./Training-Data/giantmidi_roman_move_train",
    "dataset_val_path": "./Training-Data/giantmidi_roman_move_test",
    # Training settings
    "save_every": 1,
    "batch_size": 8,
    "num_workers": 0,
    },
'AE_style_roman_tester_v1': {
    'model_type': 'AE_style_roman',
    'description': 'Small tester for the roman-movement FiLM model (5 movements + NULL). Resumable from AE_style_tester_v2.',
    'train_log': '',
    'ckpt_file_name': '',
    'init_from_ckpt': './save_models/AE_style_tester_v2_5_eps_294_steps_0.6602_loss_0.7962_acc.pth',
    'seq_len': 512,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 512,
    'num_layers': 4,
    'style_encoder_depth': 2,
    'heads': 32,
    'num_buttons': 19,
    # Roman-movement conditioning
    'harm_cond_dim': 256,
    'harm_film_start_frac': 0.5,
    'harm_film_scale_limit': 0.5,
    'harm_film_shift_limit': 0.5,
    'loss_film_reg': 0.01,
    'harmony_drop_prob': 0.3,
    'pc_bias_weight': 0.0,
    'chords_jitter': False,
    # Loss weights (style/button)
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths (roman-movement pickles)
    "dataset_train_path": "./Training-Data/giantmidi_roman_move_train",
    "dataset_val_path": "./Training-Data/giantmidi_roman_move_test",
    # Training settings
    "save_every": 1,
    "batch_size": 16,
    "num_workers": 0,
    },
'AE_antic_style_v1': {
    'model_type': 'AE_antic_style',
    'description': 'Style cross-attention + anticipation for user-injected notes (AE_style_v2 base).',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_antic_style_v1_1_eps_2322_steps_0.8459_loss_0.7852_acc.pth',
    'seq_len': 256,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,
    'style_encoder_depth': 4,
    'heads': 32,
    'num_buttons': 19,
    # Anticipation parameters
    'anticipation_delta': 4,
    'anticipation_rate': 0.15,
    'ar_prob': 0.5,
    'random_prob': 0.25,
    'anticipation_min_span': 5,
    'anticipation_max_span': 20,
    # Loss weights
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.2,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_test",
    # Training settings
    "save_every": 1,
    "batch_size": 8,
    "num_workers": 0,
    },
'AE_antic_style_tester_v1': {
    'model_type': 'AE_antic_style',
    'description': 'Style cross-attention + anticipation for user-injected notes (AE_style_v2 base).',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_antic_style_tester_v1_35_eps_252_steps_1.6014_loss_1.1014_val_loss_0.8672_acc.pth',
    'seq_len': 512,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 512,
    'num_layers': 4,
    'style_encoder_depth': 4,
    'heads': 32,
    'num_buttons': 19,
    # Anticipation parameters
    'anticipation_delta': 8,
    'anticipation_rate': 0.15, # per-position control probability for random mode 
    'ar_prob': 0.5,
    'random_prob': 0., # probability of random-control strategy  (default 0.25) 
    # span_prob = 0.5 = 1 - ar_prob - random_prob
    'anticipation_min_span': 8,
    'anticipation_max_span': 50,
    # Loss weights
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.15,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_test",
    # Training settings
    "save_every": 1,
    "batch_size": 16,
    "num_workers": 10,
    },
'AE_antic_style_joker_tester_v1': {
    'model_type': 'AE_antic_style_joker',
    'description': 'Style cross-attention + anticipation for user-injected notes (AE_style_v2 base).',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_antic_style_joker_tester_v1_76_eps_658_steps_0.8148_loss_0.7022_val_loss_0.8047_acc.pth',
    'seq_len': 512,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 512,
    'num_layers': 4,
    'style_encoder_depth': 4,
    'heads': 32,
    'num_buttons': 19,
    # Anticipation parameters
    'anticipation_delta': 8,
    'anticipation_rate': 0.15, # per-position control probability for random mode 
    'ar_prob': 0.5,
    'random_prob': 0., # probability of random-control strategy  (default 0.25) 
    # span_prob = 0.5 = 1 - ar_prob - random_prob
    'anticipation_min_span': 8,
    'anticipation_max_span': 50,
    'joker_prob': 0.15,
    # Loss weights
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.15,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_test",
    # Training settings
    "save_every": 2,
    "batch_size": 16,
    "num_workers": 0,
    },
'AE_antic_style_joker_v1': {
    'model_type': 'AE_antic_style_joker',
    'description': 'Style cross-attention + anticipation + joker button full model.',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 512,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,
    'style_encoder_depth': 4,
    'heads': 32,
    'num_buttons': 19,
    # Anticipation parameters
    'anticipation_delta': 8,
    'anticipation_rate': 0.15, # per-position control probability for random mode 
    'ar_prob': 0.5,
    'random_prob': 0., # probability of random-control strategy  (default 0.25) 
    # span_prob = 0.5 = 1 - ar_prob - random_prob
    'anticipation_min_span': 8,
    'anticipation_max_span': 50,
    'joker_prob': 0.15,
    # Loss weights
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.15,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_test",
    # Training settings
    "save_every": 1,
    "batch_size": 8,
    "num_workers": 0,
    },
'AE_antic_style_v2': {
    'model_type': 'AE_antic_style',
    'description': 'Style cross-attention + anticipation for user-injected notes (AE_style_v2 base).',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 512,
    'style_seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,
    'style_encoder_depth': 4,
    'heads': 32,
    'num_buttons': 19,
    # Anticipation parameters
    'anticipation_delta': 4,
    'anticipation_rate': 0.15,
    'ar_prob': 0.5,
    'random_prob': 0.25,
    'anticipation_min_span': 5,
    'anticipation_max_span': 20,
    # Loss weights
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.2,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_test",
    # Training settings
    "save_every": 5,
    "batch_size": 8,
    "num_workers": 0,
    },
'no_dtime_joker_tester_v1': {
    'model_type': 'autoencoder_no_dtime_joker',
    'description': 'full model, autoencoder, no encoder, no button loss, full dataset',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 512,
    'num_layers': 4,
    'heads': 32,
    'num_buttons': 8,
    # Loss weights
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_test",
    # Training settings
    "save_every": 15,
    "batch_size": 16,
    "num_workers": 10,
    },
'no_dtime_joker_v1': {
    'model_type': 'autoencoder_no_dtime_joker',
    'description': 'full model',
    'train_log': '',
    'ckpt_file_name': './save_models/no_dtime_joker_v1_75_eps_1176_steps_1.5117_loss_0.5527_acc.pth',
    'seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,
    'heads': 32,
    'num_buttons': 8,
    # Loss weights
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_test",
    # Training settings
    "save_every": 5,
    "batch_size": 16,
    "num_workers": 8,
    },

'no_dtime_joker_18buttons_v1': {
    'model_type': 'autoencoder_no_dtime_joker',
    'description': 'full model',
    'train_log': '',
    'ckpt_file_name': './save_models/no_dtime_joker_18buttons_v1_6_eps_280_steps_0.9987_loss_0.7017_acc.pth',
    'seq_len': 1024,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,
    'heads': 32,
    'num_buttons': 18,
    # Loss weights
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_chann_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_chann_test",
    # Training settings
    "save_every": 2,
    "batch_size": 16,
    "num_workers": 6,
    },

'no_dtime_21buttons_v1': {
    'model_type': 'autoencoder_no_dtime',
    'description': 'full model, 21 buttons',
    'train_log': '',
    'ckpt_file_name': '',
    'seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,
    'heads': 32,
    'num_buttons': 21,
    # Loss weights
    'loss_margin': 0.1,
    'loss_contour': 0.1,
    'loss_deviate': 0.1,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_test",
    # Training settings
    "save_every": 5,
    "batch_size": 16,
    "num_workers": 8,
    },
# Residual harmony steering: frozen base + GRU logit correction
# Residual chord adapter: frozen base + MLP hidden-state correction
'AE_residual_v1': {
    'model_type': 'ae_buttons_p_residual',
    'description': 'Chord-conditioned MLP residual adapter on frozen base autoencoder',
    'train_log': '',
    'ckpt_file_name': './save_models/AE_residual_v1_105_eps_954_steps_1.397_loss_0.5571_acc.pth',
    'base_model_name': 'no_dtime_joker_v1',
    'seq_len': 512,
    'pad_idx': 128,
    'emb_dim': 2048,
    'num_layers': 4,
    'heads': 32,
    'num_buttons': 8,
    # Chord adapter params
    'chord_emb_dim': 256,
    'use_bass': True,
    'adapter_hidden': 1024,
    'adapter_lambda': 5.0,
    'logit_bias_scale': 1.0,
    'chord_dropout': 0.,
    # Loss weights (only recons for residual training)
    'loss_margin': 0,
    'loss_contour': 0,
    'loss_deviate': 0,
    # Dataset paths
    "dataset_train_path": "./Training-Data/giantmidi_full_w_chords_train",
    "dataset_val_path": "./Training-Data/giantmidi_full_w_chords_test",
    # Training settings
    "save_every": 15,
    "batch_size": 16,
    "num_workers": 10,
    },
}





#===================================================================================================

# Momentary chord guidance; no key, anticipation, planner or history masking.
MODELS_PARAMETERS['D_Chord_Joker_little_v1'] = {
    **MODELS_PARAMETERS['D_Base_Joker_little_v1'],
    'model_type': 'D_Chord_Joker',
    'description': 'Frozen base joker with held chroma + anchor chord FiLM and release-to-free generation.',
    'init_from_ckpt': MODELS_PARAMETERS['D_Base_Joker_little_v1']['ckpt_file_name'],
    'ckpt_file_name': './save_models/D_Chord_Joker_latest.pth',
    'dataset_train_path': './Training-Data/giantmidi_full_w_chords_train.pickle',
    'dataset_val_path': './Training-Data/giantmidi_full_w_chords_test.pickle',
    'chord_cond_dim': 128,
    'chord_film_start_frac': 0.5,
    'chord_film_scale_limit': 0.5,
    'chord_film_shift_limit': 0.5,
    'chord_whole_span_prob': 0.5,
    'chord_validation_seed': 1729,
    'num_workers': 0,  # Sampling is cheap; spawned workers would copy the large NumPy corpus.
    'loss_film_reg': 0.01,
    # train_chords.py: linear warmup to learning_rate, cosine decay to chord_min_lr, stop at chord_total_steps.
    'learning_rate': 3e-4,
    'chord_warmup_steps': 2_000,
    'chord_min_lr': 1e-5,
    # First runs ended at 300k (about 480 epochs of 627 steps on the unseen split). Resumed to 400k: the
    # cosine is stretched, so at 300k the lr rises from 1e-5 to about 5.3e-5 and decays to 1e-5 again.
    'chord_total_steps': 400_000,
    'chord_validate_every_epochs': 5,  # Keep save_every a multiple, so named checkpoints carry a full validation.
    'save_every': 20,
}

# Step 2 comparison: identical base/adapter initialization, separate checkpoints.
# All validation and performance still use full available pitch history.
MODELS_PARAMETERS['D_Chord_Joker_full_history_v1'] = {
    **MODELS_PARAMETERS['D_Chord_Joker_little_v1'],
    'description': 'Full-history control for the mixed-history chord adapter experiment.',
    'ckpt_file_name': './save_models/D_Chord_Joker_full_history_latest.pth',
    'chord_training_seed': 42,
    'chord_history_mode': 'full',
    'chord_history_mask_enabled': True,
    'chord_short_history_lengths': (64, 128, 256),
    'chord_mask_span': (8, 32),
}
MODELS_PARAMETERS['D_Chord_Joker_mixed_history_v1'] = {
    **MODELS_PARAMETERS['D_Chord_Joker_full_history_v1'],
    'description': 'Chord adapter trained with 50% full, 25% shortened, 25% masked history.',
    'ckpt_file_name': './save_models/D_Chord_Joker_mixed_history_latest.pth',
    'chord_history_mode': 'mixed',
}

# Steps 2+3 of docs/D_Chord_Joker_steering_plan.md.
# Step 2: train and validate only on pieces the frozen base never saw (filter_unseen_pickles.py),
# so the chord is real information instead of something the base already knows by heart.
# Step 3: 60 % of training windows press the chord at a real chord change, and notes right after
# a change weigh up to 1 + 4 = 5x in the loss, fading over ~3 notes. Validation stays unweighted.
MODELS_PARAMETERS['D_Chord_Joker_unseen_onset_v1'] = {
    **MODELS_PARAMETERS['D_Chord_Joker_little_v1'],
    'description': 'Chord adapter trained on base-unseen pieces with onset-centred windows and onset loss weights.',
    'ckpt_file_name': './save_models/D_Chord_Joker_unseen_onset_latest_best.pth',
    'dataset_train_path': './Training-Data/giantmidi_full_w_chords_unseen_train.pickle',
    'dataset_val_path': './Training-Data/giantmidi_full_w_chords_unseen_test.pickle',
    'chord_onset_prob': 0.6,
    'chord_onset_weight': 4.0,
    'chord_onset_tau': 3.0,
}

# Second adapter over D_Chord_Joker_unseen_onset_v1: holding the change control asks for a new
# chord without naming it (the model chooses). The trained chord adapter is loaded and frozen, so
# chord controls keep their strength; only the change adapter learns. Every training window presses
# at a structural change: both chords last >= 4 notes and the new one adds >= 2 pitch classes.
MODELS_PARAMETERS['D_Chord_Joker_change_v1'] = {
    **MODELS_PARAMETERS['D_Chord_Joker_unseen_onset_v1'],
    'description': 'Frozen unseen-onset chord adapter plus a change adapter that never names the chord.',
    'init_from_ckpt': MODELS_PARAMETERS['D_Chord_Joker_unseen_onset_v1']['ckpt_file_name'],
    'ckpt_file_name': './save_models/D_Chord_Joker_change_latest_best.pth',
    'chord_change_enabled': True,
    'chord_change_min_notes': 4,
    'chord_change_min_new_tones': 2,
}

# Stronger chords through the training data, without touching the logits at generation. Each preset
# differs from D_Chord_Joker_unseen_onset_v1 only in its training windows, and starts from a new adapter.
# Clear passages: chords of at least 4 notes with at least 70 % chord notes. In the unseen train split
# they are 55.6 % of the labelled notes, with 86.2 % chord notes against 71.0 % for all of them.
MODELS_PARAMETERS['D_Chord_Joker_clear_v1'] = {
    **MODELS_PARAMETERS['D_Chord_Joker_unseen_onset_v1'],
    'description': 'Chord adapter trained only on chords that the notes clearly follow.',
    'ckpt_file_name': './save_models/D_Chord_Joker_clear_latest_best.pth',
    'chord_clear_min_rate': 0.7,
}
# Transposed continuations: half of the windows move the notes from the press on, and their chord, by
# up to a tritone, because training otherwise always presses the chord that the notes really follow.
MODELS_PARAMETERS['D_Chord_Joker_transposed_v1'] = {
    **MODELS_PARAMETERS['D_Chord_Joker_unseen_onset_v1'],
    'description': 'Chord adapter also trained on real notes following a chord the history did not expect.',
    'ckpt_file_name': './save_models/D_Chord_Joker_transposed_latest_best.pth',
    'chord_continuation_transpose_prob': 0.5,
}

# train_style_chords.py, stage 1: the chord adapter of D_Chord_Joker_unseen_onset_v1 over the
# frozen style joker tester. Same chord settings, data, onset windows and LR schedule; the unseen
# pieces are also unseen by this base (it trained on giantmidi_full_train too).
MODELS_PARAMETERS['AE_style_jokerParam_chords'] = {
    **MODELS_PARAMETERS['AE_style_jokerParam_tester_v2'],
    'model_type': 'AE_style_jokerParam_chords',
    'description': 'Frozen style joker tester with held chroma + anchor chord FiLM.',
    'init_from_ckpt': MODELS_PARAMETERS['AE_style_jokerParam_tester_v2']['ckpt_file_name'],
    'ckpt_file_name': './save_models/AE_style_jokerParam_chords_best.pth',  # Best: ..._chords_best.pth
    'dataset_train_path': './Training-Data/giantmidi_full_w_chords_unseen_train.pickle',
    'dataset_val_path': './Training-Data/giantmidi_full_w_chords_unseen_test.pickle',
    'chord_cond_dim': 128,
    'chord_film_start_frac': 0.5,
    'chord_film_scale_limit': 0.5,
    'chord_film_shift_limit': 0.5,
    'chord_whole_span_prob': 0.5,
    'chord_validation_seed': 1729,
    'chord_onset_prob': 0.6,
    'chord_onset_weight': 4.0,
    'chord_onset_tau': 3.0,
    'num_workers': 0,  # Sampling is cheap; spawned workers would copy the large NumPy corpus.
    'loss_film_reg': 0.01,
    # Linear warmup to learning_rate, cosine decay to chord_min_lr, stop at chord_total_steps.
    'learning_rate': 3e-4,
    'chord_warmup_steps': 2_000,
    'chord_min_lr': 1e-5,
    # First run ended at 400k (about 657 epochs of 609 steps). Resumed to 500k: the cosine is
    # stretched, so at 400k the lr rises from 1e-5 to about 3.8e-5 and decays to 1e-5 again.
    'chord_total_steps': 500_000,
    'chord_validate_every_epochs': 5,  # Keep save_every a multiple, so named checkpoints carry a full validation.
    'save_every': 20,
}

# train_style_chords.py, stage 2: the change adapter of D_Chord_Joker_change_v1 over the best
# stage-1 checkpoint, whose chord adapter stays frozen.
MODELS_PARAMETERS['AE_style_jokerParam_change'] = {
    **MODELS_PARAMETERS['AE_style_jokerParam_chords'],
    'description': 'Frozen style joker chord model plus a change adapter that never names the chord.',
    'init_from_ckpt': './save_models/AE_style_jokerParam_chords_best.pth',
    'ckpt_file_name': './save_models/AE_style_jokerParam_change_best.pth',
    'chord_change_enabled': True,
    'chord_change_min_notes': 4,
    'chord_change_min_new_tones': 2,
}

# train_style_chords.py, stage 1 on clear passages only, as D_Chord_Joker_clear_v1 but with a lower bar:
# 0.6 keeps 71 % of the press targets, 81.5 % of them chord notes (0.7: 55 % at 86 %; all: 71 %).
# A new chord adapter starts from the frozen style joker. Run it alone with MODEL_NAME.
MODELS_PARAMETERS['AE_style_jokerParam_chords_clear'] = {
    **MODELS_PARAMETERS['AE_style_jokerParam_chords'],
    'description': 'Style joker chord adapter trained only on chords that at least 60 % of their notes follow.',
    'ckpt_file_name': './save_models/AE_style_jokerParam_chords_clear_best.pth',  # Best: ..._clear_best.pth
    'chord_clear_min_rate': 0.6,
    'chord_total_steps': 400_000,  # As the first stage-1 run; the 500k above came from resuming it.
}

# Tension adapts the existing pitch prior without changing its frozen weights.
MODELS_PARAMETERS['D_Tension_Joker_little_v1'] = {
    **MODELS_PARAMETERS['D_Base_Joker_little_v1'],
    'model_type': 'D_Tension_Joker',
    'description': 'Frozen base joker with five latched tension levels and gated home-key FiLM.',
    'init_from_ckpt': MODELS_PARAMETERS['D_Base_Joker_little_v1']['ckpt_file_name'],
    'ckpt_file_name': './save_models/D_Tension_Joker_latest.pth',
    'dataset_train_path': './Training-Data/giantmidi_key_tension_train',
    # Validation is a deterministic piece-level subset of this same training file.
    'dataset_val_path': './Training-Data/giantmidi_key_tension_train',
    'dataset_test_path': './Training-Data/giantmidi_key_tension_test',
    'tens_validation_fraction': 0.05,
    'tens_split_seed': 42,
    'tens_validation_seed': 1729,
    'tens_cond_dim': 128,
    'tens_film_start_frac': 0.5,
    'tens_film_scale_limit': 0.5,
    'tens_film_shift_limit': 0.5,
    'tens_p_all_cond': 0.2,
    'tens_lead_max': 6,
    'tens_transition_prob': 0.5,
    # Fixed held-out generation benchmark; paired levels 0..4 and free at CFG 1.
    'tens_control_pieces': 8,
    'tens_control_seeds': 2,
    'tens_control_seed': 314159,
    'tens_control_primer': 300,
    'tens_control_notes': 48,
    'tens_control_settle': 6,
    'tens_control_temperature': 1.0,
    'tens_control_guidance': 1.0,
    'tens_control_nll_tolerance': 0.02,
    'tens_control_repeat_tolerance': 0.1,
    'tens_calibration_path': None,
    'home_key_drop_prob': 0.1,
    'loss_film_reg': 0.01,
    'learning_rate': 1e-4,
    'epochs': None,  # Continue until Ctrl+C; latest/control-best save every epoch.
    'save_every': 15,
    'tens_max_samples': 0,
    'tens_max_val_samples': 0,
    'base_training_overlap': 'unknown',
}

# Tension adapts the existing pitch prior without changing its frozen weights.
MODELS_PARAMETERS['D_Tension_Joker_little_v2'] = {
    **MODELS_PARAMETERS['D_Base_Joker_little_v1'],
    'model_type': 'D_Tension_Joker',
    'description': 'Frozen base joker with five latched tension levels and gated home-key FiLM, anticipating tension levels.',
    'init_from_ckpt': MODELS_PARAMETERS['D_Base_Joker_little_v1']['ckpt_file_name'],
    'ckpt_file_name': './save_models/D_Tension_Joker_latest_best_control_445129_steps.pth',
    'dataset_train_path': './Training-Data/giantmidi_key_tension_train',
    # Validation is a deterministic piece-level subset of this same training file.
    'dataset_val_path': './Training-Data/giantmidi_key_tension_train',
    'dataset_test_path': './Training-Data/giantmidi_key_tension_test',
    'tens_validation_fraction': 0.05,
    'tens_split_seed': 42,
    'tens_validation_seed': 1729,
    'tens_cond_dim': 128,
    'tens_film_start_frac': 0.5,
    'tens_film_scale_limit': 0.5,
    'tens_film_shift_limit': 0.5,
    'tens_p_all_cond': 0.2,
    'tens_lead_max': 6,
    'tens_transition_prob': 0.5,
    # Fixed held-out generation benchmark; paired levels 0..4 and free at CFG 1.
    'tens_control_pieces': 8,
    'tens_control_seeds': 2,
    'tens_control_seed': 314159,
    'tens_control_primer': 300,
    'tens_control_notes': 48,
    'tens_control_settle': 6,
    'tens_control_temperature': 1.0,
    'tens_control_guidance': 1.0,
    'tens_control_nll_tolerance': 0.02,
    'tens_control_repeat_tolerance': 0.1,
    'tens_calibration_path': None,
    'home_key_drop_prob': 0.1,
    'loss_film_reg': 0.01,
    'learning_rate': 1e-4,
    'epochs': None,  # Continue until Ctrl+C; latest/control-best save every epoch.
    'save_every': 15,
    'tens_max_samples': 0,
    'tens_max_val_samples': 0,
    'base_training_overlap': 'unknown',
}
MODELS_PARAMETERS['D_Tension_Joker_tester_v1'] = {
    **MODELS_PARAMETERS['D_Tension_Joker_little_v1'],
    'description': 'Short tension adapter smoke run; same architecture and base checkpoint.',
    'ckpt_file_name': './save_models/D_Tension_Joker_little_v1_600_eps_1546373_steps_2.0271_loss_2.131_val_loss_0.4492_acc.pth',
    'tens_max_samples': 128,
    'tens_max_val_samples': 32,
    'tens_control_pieces': 2,
    'tens_control_seeds': 1,
    'validate_every': 16,
    'use_logs': False,
}

# Timing is an opt-in extension of the same architecture and control mapping.
MODELS_PARAMETERS['AE_style_jokerParam_dtime_tester_v1'] = {
    **MODELS_PARAMETERS['AE_style_jokerParam_tester_v2'],
    'description': 'Style + Joker with causal delta-time input conditioning',
    'init_from_ckpt': MODELS_PARAMETERS['AE_style_jokerParam_tester_v2']['ckpt_file_name'],
    'ckpt_file_name': './save_models/AE_style_jokerParam_dtime_tester_v1_199_eps_639674_steps_1.381_loss_0.8494_val_loss_0.875_acc.pth',
    'timing_enabled': True,
    # Step counts refer to optimizer updates: learn the new branch first,
    # then let the final two decoder blocks adapt at the smaller learning rate.
    'timing_warmup_steps': 1000,
    'timing_lr': 1e-4,
    'timing_decoder_lr': 1e-5,
    # Inherit the existing loss weights for comparable diagnostic metrics.
    # train_style.py still optimizes only loss_recons during timing adaptation.
}

# docs/2026-11-11_Button_loss_repair_plan.md, stage 1: the present tester and its Joker fine-tune with repaired
# button losses only. Same data (giantmidi_full_train), so the chord adapters' unseen pieces stay unseen.
#  - loss_deviate: one button off on a repeated note costs 0.1 (8.0 * (2/18)**2); the call is aligned since 2026-11-11.
#  - loss_direction_perc replaces loss_multi_step_perc: only a button moving against the pitch is penalised.
#  - loss_range replaces loss_margin: the same out-of-range penalty, without the reward for spreading positions.
# Reverted on 2026-11-12 (more chromatic maps, pitches crowded on the extreme buttons): no other preset uses these
# settings, and only these presets keep the aligned repeated-note call (deviate_aligned). Kept to explore them later.
REPAIRED_BUTTON_LOSSES = {
    'deviate_aligned': True,
    'loss_deviate': 8.0,
    'loss_multi_step_perc': 0.,
    'loss_direction_perc': 1.0,  # inside loss_contour 0.1
    'loss_margin': 0.,
    'loss_range': 0.1,
}

# Trained from scratch: MODEL_NAME=AE_style_tester_v3 python train_style.py
MODELS_PARAMETERS['AE_style_tester_v3'] = {
    **MODELS_PARAMETERS['AE_style_tester_v2'],
    'description': 'AE_style_tester_v2 with repaired button losses, trained from scratch',
    # Chosen checkpoint for the audition and the Joker fine-tune (until 2026-11-12 a placeholder).
    'ckpt_file_name': './save_models/AE_style_tester_v3_48_eps_343_steps_0.5716_loss_0.8485_val_loss_0.8574_acc.pth',
    **REPAIRED_BUTTON_LOSSES,
}

# Joker fine-tune of the chosen AE_style_tester_v3 checkpoint, as AE_style_jokerParam_tester_v2 of AE_style_tester_v2.
MODELS_PARAMETERS['AE_style_jokerParam_tester_v3'] = {
    **MODELS_PARAMETERS['AE_style_jokerParam_tester_v2'],
    'description': 'AE_style_jokerParam_tester_v2 with repaired button losses, fine-tuned from AE_style_tester_v3',
    'init_from_ckpt': MODELS_PARAMETERS['AE_style_tester_v3']['ckpt_file_name'],
    'ckpt_file_name': './save_models/AE_style_jokerParam_tester_v3_SET_AFTER_TRAINING.pth',
    **REPAIRED_BUTTON_LOSSES,
}

# One change at a time (2026-11-12): AE_style_tester_v3 put 38 % of the notes on buttons 0 and 18 and its map became
# chromatic (test/button_map_chromatic.py). This keeps all of AE_style_tester_v2's losses (multi-step contour, margin
# with its spreading reward) and changes only the repeated-note rule: aligned in AE_style.forward since 2026-11-11 and
# raised from 0.1 to v3's 8.0. If it keeps v2's map, the contour and margin changes caused v3's chromatic map.
# Fine-tuned from v2's checkpoint: MODEL_NAME=AE_style_tester_v2_repeat_fix python train_style.py
MODELS_PARAMETERS['AE_style_tester_v2_repeat_fix'] = {
    **MODELS_PARAMETERS['AE_style_tester_v2'],
    'description': 'AE_style_tester_v2 fine-tuned with only the repaired repeated-note rule (loss_deviate 8.0)',
    'init_from_ckpt': MODELS_PARAMETERS['AE_style_tester_v2']['ckpt_file_name'],
    'ckpt_file_name': './save_models/AE_style_tester_v2_repeat_fix_78_eps_553_steps_0.7201_loss_0.7099_val_loss_0.8861_acc.pth',
    'loss_deviate': REPAIRED_BUTTON_LOSSES['loss_deviate'],
}

# docs/2026-11-11_Button_loss_repair_plan.md, stage 2: AE_style_tester_v2 fine-tuned so that the reference pitch lands on
# button 7, with v2's own button losses (stage 1 reverted on 2026-11-12; until then this preset was
# AE_style_tester_v4, a fine-tune of AE_style_tester_v3, never trained). The reference pitch is the tonic of the
# passage's key in the octave of the Reins layout (its button 7, pitch_reins.reference_pitches); the key is the
# RNBert local key covering most of the passage's notes.
# Training: the chord-pickle pieces the base already trained on (filter_unseen_pickles.py), so no new pieces.
# Validation: the chord adapters' training pieces, which no style model trained on; the tests use the other unseen split.
# The name does not start with AE_style_tester_v2_, so resuming v2 never picks up its checkpoints.
# MODEL_NAME=AE_style_tester_tonic_v1 python train_style.py
MODELS_PARAMETERS['AE_style_tester_tonic_v1'] = {
    **MODELS_PARAMETERS['AE_style_tester_v2'],
    'description': 'AE_style_tester_v2 fine-tuned with the tonic of the passage on button 7',
    'init_from_ckpt': MODELS_PARAMETERS['AE_style_tester_v2']['ckpt_file_name'],
    'ckpt_file_name': './save_models/AE_style_tester_tonic_v1_129_eps_1040_steps_1.2938_loss_0.8237_val_loss_0.8025_acc.pth',
    'loss_tonic': 0.1,  # 0.1 per tonic note for one button beyond half a button from button 7 (squared), as loss_deviate
    'tonic_button': 7,
    'dataset_train_path': './Training-Data/giantmidi_full_w_chords_seen_train',
    'dataset_val_path': './Training-Data/giantmidi_full_w_chords_unseen_train',
}

# 2026-11-14: tonic_v1 put the tonic on button 7 (53 % of the tonic notes) but squeezed its neighbours onto it too:
# about 10 different pitches per passage on button 7, only 18 % of them the tonic, so pressing 7 gave the tonic no more
# often than v2 (test/align_tonic_button_7.py) and the map lost contour (test/button_map_compression.py). The same
# fine-tune with the two-sided tonic term: the other notes stay off button 7, those below the tonic under it and those
# above over it. From v2 again, not from tonic_v1, so the squeezed map is not the starting point.
# MODEL_NAME=AE_style_tester_tonic_v2 python train_style.py
MODELS_PARAMETERS['AE_style_tester_tonic_v2'] = {
    **MODELS_PARAMETERS['AE_style_tester_tonic_v1'],
    'description': 'AE_style_tester_v2 fine-tuned with the tonic of the passage on button 7 and the other notes off it',
    'ckpt_file_name': './save_models/AE_style_tester_tonic_v2_342_eps_2744_steps_0.7866_loss_1.1435_val_loss_0.9041_acc.pth',
    'tonic_two_sided': True,
}

# The same run 5 epochs (40 steps) earlier, so that the tests, which take presets, can compare both saved checkpoints.
MODELS_PARAMETERS['AE_style_tester_tonic_v2_epoch337'] = {
    **MODELS_PARAMETERS['AE_style_tester_tonic_v2'],
    'ckpt_file_name': './save_models/AE_style_tester_tonic_v2_337_eps_2704_steps_0.9262_loss_0.8976_val_loss_0.8457_acc.pth',
}

# 2026-11-14: buttons that copy the shape of the pitches. Each note's target is its place between the lowest and the
# highest pitch of the 33 notes around it, spread over the 19 buttons (normalized_position_loss with a tolerance of half a
# button). It is the only button loss: v2's multi-step contour loss asked a semitone step to move 9 buttons and a leap of
# 9 semitones only 1, the spreading reward of the margin loss is not needed because the target fills the buttons, and
# repeated notes in one window get the same target, so no repeated-note rule. Fine-tuned from v2's checkpoint on v2's own
# data, so only the button losses change. Exploratory on unseen test passages: v2's encoder is a median 2.8 buttons
# from this target, so the decoder has to relearn most buttons.
# MODEL_NAME=AE_style_tester_frame_v1 python train_style.py
MODELS_PARAMETERS['AE_style_tester_frame_v1'] = {
    **MODELS_PARAMETERS['AE_style_tester_v2'],
    'description': 'AE_style_tester_v2 fine-tuned with the frame loss as its only button loss',
    'init_from_ckpt': MODELS_PARAMETERS['AE_style_tester_v2']['ckpt_file_name'],
    'ckpt_file_name': './save_models/AE_style_tester_frame_v1_best_205_eps_1442_steps_0.4670_val_loss.pth',
    'loss_contour': 0.,
    'loss_multi_step_perc': 0.,
    'loss_margin': 0.,
    'loss_deviate': 0.,
    'loss_norm_pos': 0.1,
    'norm_pos_window': 33,  # notes around each note, itself included
    'norm_pos_tolerance': 0.5,  # buttons
}

# 2026-11-20: frame_v1's target used the 16 notes after each note, which a player cannot give, and its encoder passed them
# to the decoder through the earlier buttons (test/button_future_leak.py: real note 76.8 % with the whole passage encoded,
# 53.6 % with the buttons given note by note; v2 66.7 / 64.5 %), so in play rising runs climbed to the top of the keyboard.
# Here each note's target uses only the 64 notes before it (loss_funcs.recent_frame_loss): its place between their lowest
# and highest pitch on buttons 1-17, buttons 0 and 18 for notes below or above them, a range of at least 16 semitones.
# The user chose a past-only target with the bidirectional encoder, spare end buttons and at least about one semitone per
# button; 64 notes and buttons 1-17 came from comparing fixed rules on the unseen test passages (exploratory: heights off
# 4.4 % against v2's 9.3 %, contour as v2). Everything else as frame_v1 (from v2's checkpoint, v2's data, weight 0.1,
# tolerance half a button), so only the target changes.
# MODEL_NAME=AE_style_tester_frame_v2 python train_style.py
MODELS_PARAMETERS['AE_style_tester_frame_v2'] = {
    **MODELS_PARAMETERS['AE_style_tester_frame_v1'],
    'description': 'AE_style_tester_v2 fine-tuned with a past-only frame loss as its only button loss',
    'ckpt_file_name': './save_models/AE_style_tester_frame_v2_best_308_eps_2163_steps_0.4553_val_loss.pth',
    'norm_pos_window': 64,  # notes before each note, itself not included
    'norm_pos_past_only': True,
}

# 2026-11-22: frame_v2's encoder still sends the button the other way on 0.84 % of consecutive pitch moves (v2 0.38 %),
# for example at the top of the scale runs of test10 (notes 81, 83, 84 on buttons 15, 13, 14; target 12, 14, 15). The user
# asked for a term that keeps the height order of the last 6 notes in the buttons. loss_funcs.agreed_order_loss penalises
# reversed output pairs up to 5 notes apart, but only where the pitch order and frame_v2's target agree, because the
# target itself reverses the pitch order across zoom changes (exploratory: 0.35 % of consecutive pairs, 1.16 % of pairs
# 2-5 apart; 43 % of a plain pitch-order penalty would have pulled against the frame loss). Fine-tuned from frame_v2's
# best checkpoint, not from v2, on the same data and with frame_v2's frame loss; weight 0.1 as the frame loss, so a pair
# reversed by one button costs as much as a note one button beyond its tolerance.
# MODEL_NAME=AE_style_tester_frame_v2_order python train_style.py
MODELS_PARAMETERS['AE_style_tester_frame_v2_order'] = {
    **MODELS_PARAMETERS['AE_style_tester_frame_v2'],
    'description': 'AE_style_tester_frame_v2 fine-tuned with an order term on the pairs where pitch and frame target agree',
    'init_from_ckpt': MODELS_PARAMETERS['AE_style_tester_frame_v2']['ckpt_file_name'],
    'ckpt_file_name': './save_models/AE_style_tester_frame_v2_order_SET_AFTER_TRAINING.pth',
    'loss_order': 0.1,
}

# 2026-11-28, docs/2026-11-28_Combined_conditioning_training_plan.md, step 2. Two versions of one combined model that
# differ only in their base: version A keeps AE_style_tester_v2's button map (its losses: multi-step contour, margin
# with its spreading reward, repeated-note rule), version B keeps AE_style_tester_frame_v2's (the past-only frame loss).
# Neither fixes the tonic on button 7. Each note gets a button, the joker or a fine arrow 0-6; the joker and arrows act
# on melody notes (MIDI channel 1) only, as the player's second hand, in the passages of the joker recipe
# (train_style.make_melody_control_masks). The encoder and the style encoder stay frozen, so their losses would do
# nothing and are off: the base checkpoints carry them. As AE_style_jokerParam_tester_v2: one epoch with only the new
# parameters, then the decoder at 0.1 times the learning rate. Data: the chord pickles of the pieces both bases trained
# on, with their channels; validation on pieces neither trained on, which steps 3-4 keep for the chord adapters.
# MODEL_NAME=AE_style_combined_v2 python train_style.py
MODELS_PARAMETERS['AE_style_combined_v2'] = {
    **MODELS_PARAMETERS['AE_style_tester_v2'],
    'model_type': 'AE_style_combined',
    'description': 'AE_style_tester_v2 with buttons, joker and fine arrows per note; joker and arrows on melody notes',
    'init_from_ckpt': MODELS_PARAMETERS['AE_style_tester_v2']['ckpt_file_name'],
    'ckpt_file_name': './save_models/AE_style_combined_v2_best_19_eps_180_steps_0.6065_val_loss.pth',
    'loss_margin': 0.,
    'loss_contour': 0.,
    'loss_deviate': 0.,
    'joker_param_warmup_epochs': 1,
    'base_lr_multiplier': 0.1,
    'joker_lr_multiplier': 1.0,
    'performed_notes_only': True,  # chord pickles: chord tones, chord labels and keys are not notes
    'dataset_train_path': ['./Training-Data/giantmidi_full_w_chords_seen_train',
                           './Training-Data/giantmidi_full_w_chords_seen_test'],
    'dataset_val_path': './Training-Data/giantmidi_full_w_chords_unseen_train',
}

# Version B: the same, from frame_v2's best checkpoint.
# MODEL_NAME=AE_style_combined_frame_v2 python train_style.py
MODELS_PARAMETERS['AE_style_combined_frame_v2'] = {
    **MODELS_PARAMETERS['AE_style_combined_v2'],
    'description': 'AE_style_tester_frame_v2 with buttons, joker and fine arrows per note; joker and arrows on melody notes',
    'init_from_ckpt': MODELS_PARAMETERS['AE_style_tester_frame_v2']['ckpt_file_name'],
    'ckpt_file_name': './save_models/AE_style_combined_frame_v2_best_16_eps_153_steps_0.4786_val_loss.pth',
}

# 2026-11-29: the same two versions trained on the hand-segmented pickles instead (midis2pickles.py, DATASET
# 'sel_segmented'), whose melody channel was curated by hand, so the joker and arrows learn the real melody line. The
# pickles hold notes only, so notes_only_windows reads windows without the margin for chord events: 544 of the 734
# pieces are long enough (302 with the margin). Validation on giantmidi_sel_segmented_test: 300 recordings the training
# file lacks, whose melody is the automatic one of all_key_rnbert. An epoch is 3,025 windows, 24 times fewer than the
# chord pickles' 71,726, so the warm-up takes 24 epochs: about as many updates as the one epoch planned on those.
# MODEL_NAME=AE_style_combined_sel_v2 python train_style.py
MODELS_PARAMETERS['AE_style_combined_sel_v2'] = {
    **MODELS_PARAMETERS['AE_style_combined_v2'],
    'description': 'AE_style_combined_v2 trained on the hand-segmented melody of giantmidi_sel_segmented',
    'ckpt_file_name': './save_models/AE_style_combined_sel_v2_last_409_eps_410_steps_0.6377_val_loss.pth',
    'dataset_train_path': './Training-Data/giantmidi_sel_segmented_train',
    'dataset_val_path': './Training-Data/giantmidi_sel_segmented_test',
    'notes_only_windows': True,
    'joker_param_warmup_epochs': 24,
}
MODELS_PARAMETERS['AE_style_combined_sel_frame_v2'] = {
    **MODELS_PARAMETERS['AE_style_combined_sel_v2'],
    'description': 'AE_style_combined_frame_v2 trained on the hand-segmented melody of giantmidi_sel_segmented',
    'init_from_ckpt': MODELS_PARAMETERS['AE_style_tester_frame_v2']['ckpt_file_name'],
    'ckpt_file_name': './save_models/AE_style_combined_sel_frame_v2_SET_AFTER_TRAINING.pth',
}

# 2026-11-29: trained on the hand-segmented pickle alone, version A overfits, and on unseen pieces it does worse than
# the chord-pickle run (exploratory; the plan's step 2, "First runs"). So the chord-pickle run (best epoch 19) is
# fine-tuned on the hand-segmented pickle for a few epochs instead: all 734 curated files train, and validation stays on
# giantmidi_sel_segmented_test, as the user chose. Its new parameters are already trained, so there is no warm-up, and
# both learning rates are 10 times lower than in step 2: 1e-6 for the decoder and 1e-5 for the new parameters.
# MODEL_NAME=AE_style_combined_v2_sel_finetune python train_style.py
MODELS_PARAMETERS['AE_style_combined_v2_sel_finetune'] = {
    **MODELS_PARAMETERS['AE_style_combined_sel_v2'],
    'description': 'AE_style_combined_v2 (chord pickles) fine-tuned for a few epochs on the hand-segmented melody',
    'init_from_ckpt': './save_models/AE_style_combined_v2_best_19_eps_180_steps_0.6065_val_loss.pth',
    'ckpt_file_name': './save_models/AE_style_combined_v2_sel_finetune_SET_AFTER_TRAINING.pth',
    'joker_param_warmup_epochs': 0,
    'base_lr_multiplier': 0.01,
    'joker_lr_multiplier': 0.1,
    'epochs': 10,
}

# 2026-11-29: the curated fine-tune's validation loss only rose, so the curated windows are mixed into the chord pickles
# instead. Every batch of 16 holds 4 windows of the hand-segmented pickle (its precise melody) and 12 of the chord
# pickles (the buttons stay general); train_style.MixedStyleDataset. The joker recipe acts on the melody line of every
# window, curated or automatic. An epoch is one pass over the chord-pickle windows: 5,978 batches, about 8 passes over
# the curated file. Everything else is AE_style_combined_v2's (the user's choice): the base AE_style_tester_v2, the
# one-epoch warm-up and the learning rates, so the curated windows are the only difference from that run. Validation as
# that run, on giantmidi_full_w_chords_unseen_train, which no model trained on: its best score there, 0.6065, is the
# one to beat.
# MODEL_NAME=AE_style_combined_v2_mixed python train_style.py
MODELS_PARAMETERS['AE_style_combined_v2_mixed'] = {
    **MODELS_PARAMETERS['AE_style_combined_v2'],
    'description': 'AE_style_combined_v2 trained on, in every batch, 12 chord-pickle and 4 hand-segmented windows',
    'ckpt_file_name': './save_models/AE_style_combined_v2_mixed_best_36_eps_444_steps_0.5988_val_loss.pth',
    'dataset_curated_path': './Training-Data/giantmidi_sel_segmented_train',
    'curated_per_batch': 4,
}

# Version B (2026-11-30): the same mix, as AE_style_combined_frame_v2 (base AE_style_tester_frame_v2). Its best score on
# the same validation windows, 0.4786, is the one to beat.
# MODEL_NAME=AE_style_combined_frame_v2_mixed python train_style.py
MODELS_PARAMETERS['AE_style_combined_frame_v2_mixed'] = {
    **MODELS_PARAMETERS['AE_style_combined_frame_v2'],
    'description': 'AE_style_combined_frame_v2 trained on, in every batch, 12 chord-pickle and 4 hand-segmented windows',
    'ckpt_file_name': './save_models/AE_style_combined_frame_v2_mixed_best_48_eps_588_steps_0.4724_val_loss.pth',
    'dataset_curated_path': './Training-Data/giantmidi_sel_segmented_train',
    'curated_per_batch': 4,
}

# 2026-11-30, step 3 of docs/2026-11-28_Combined_conditioning_training_plan.md: the chord adapter of
# AE_style_jokerParam_chords_clear on the frozen step-2 model of version A, AE_style_combined_v2_mixed (the user's
# choice; best epoch 36). The same adapter, clear passages, onset windows, data and schedule (400,000 steps). The
# windows also carry the melody channel, so the chord trains under buttons, the joker and the arrows, with the spans of
# step 2. Validation adds the arrow mode, and the best checkpoint has the lowest mean nll_true over the three modes.
# As train_style.py (the user's choice), validation runs every epoch on 256 fixed windows spread over the validation
# file, so its numbers are not comparable with chords_clear's, which used all of them every 5 epochs.
# MODEL_NAME=AE_style_combined_v2_chords python train_style_chords.py
MODELS_PARAMETERS['AE_style_combined_v2_chords'] = {
    **MODELS_PARAMETERS['AE_style_jokerParam_chords_clear'],
    'model_type': 'AE_style_combined_chords',
    'description': 'AE_style_combined_v2_mixed (frozen) with the chord adapter of AE_style_jokerParam_chords_clear',
    'init_from_ckpt': MODELS_PARAMETERS['AE_style_combined_v2_mixed']['ckpt_file_name'],
    'ckpt_file_name': './save_models/AE_style_combined_v2_chords_best_691_eps_309356_steps_0.5208_val_loss.pth',  # Best: ..._chords_best_<epoch>_eps_....pth
    'chord_validate_every_epochs': 1,
    'chord_max_val_samples': 256,
}

# Version B (2026-12-01): the same, on the frozen step-2 model of version B, AE_style_combined_frame_v2_mixed (best
# epoch 48). Both bases share one architecture, so only the base and the file names change.
# MODEL_NAME=AE_style_combined_frame_v2_chords python train_style_chords.py
MODELS_PARAMETERS['AE_style_combined_frame_v2_chords'] = {
    **MODELS_PARAMETERS['AE_style_combined_v2_chords'],
    'description': 'AE_style_combined_frame_v2_mixed (frozen) with the chord adapter of AE_style_jokerParam_chords_clear',
    'init_from_ckpt': MODELS_PARAMETERS['AE_style_combined_frame_v2_mixed']['ckpt_file_name'],
    'ckpt_file_name': './save_models/AE_style_combined_frame_v2_chords_best_606_eps_271329_steps_0.4591_val_loss.pth',  # Best: ..._chords_best_<epoch>_eps_....pth
}

# 2026-12-01: versions A and B again, with the chord adapter trained as AE_style_jokerParam_chords instead of
# AE_style_jokerParam_chords_clear: every chord is a target, not only the clear ones (chord_clear_min_rate off), in
# training and in validation, so their validation scores are not comparable with the clear runs'. The schedule stays
# at 400,000 steps, so the clear filter is the only difference (AE_style_jokerParam_chords's 500,000 came from resuming).
# The names do not start with <clear run>_, so a resumed clear run never takes these files for its own.
# MODEL_NAME=AE_style_combined_v2_all_chords python train_style_chords.py
MODELS_PARAMETERS['AE_style_combined_v2_all_chords'] = {
    **MODELS_PARAMETERS['AE_style_combined_v2_chords'],
    'description': 'AE_style_combined_v2_mixed (frozen) with the chord adapter of AE_style_jokerParam_chords',
    'ckpt_file_name': './save_models/AE_style_combined_v2_all_chords_best_270_eps_170730_steps_0.5467_val_loss.pth',  # Best: ..._all_chords_best_<epoch>_eps_....pth
    'chord_clear_min_rate': 0.0,
}

# MODEL_NAME=AE_style_combined_frame_v2_all_chords python train_style_chords.py
MODELS_PARAMETERS['AE_style_combined_frame_v2_all_chords'] = {
    **MODELS_PARAMETERS['AE_style_combined_frame_v2_chords'],
    'description': 'AE_style_combined_frame_v2_mixed (frozen) with the chord adapter of AE_style_jokerParam_chords',
    'ckpt_file_name': './save_models/AE_style_combined_frame_v2_all_chords_best_183_eps_115920_steps_0.4714_val_loss',  # Best: ..._all_chords_best_<epoch>_eps_....pth
    'chord_clear_min_rate': 0.0,
}

# 2026-12-04, the long-term plan: the model reads the coming chords and keys, so the agent's plan can lead the piece
# without a press for every chord. The plan adapter starts from the trained chord adapter of AE_style_combined_v2_chords
# (the user's choice) on the same frozen base, AE_style_combined_v2_mixed; its look-ahead layers start at zero. Every
# labelled note of a window is a target, under the plan as it stood when that note was predicted: the current chord, the
# next 3 chords and the current and next RNBert keys, with the notes until each change. The planned lengths are the real
# ones times a factor between 1/1.5 and 1.5, and a quarter of the training windows show no future. Data: the unseen
# pickles without the pieces the combined models also trained on (python filter_unseen_pickles.py no_curated).
# 2026-12-05, the user's choice: two adapters, and the plan holds keys only (the pianist barely anticipates the next
# chord, but the next key's notes rise over the 64 notes before a key change). The chord adapter of
# AE_style_combined_v2_chords stays frozen and gets the window's real chords in half the windows; the key adapter is new
# and starts at zero, so the untrained model is AE_style_combined_v2_chords. Every note of known key is a target. A
# quarter of the training windows announce a wrong next key until a random note before the change (re-planned).
# 400,000 steps, the chord adapter's schedule (inherited), since this adapter starts from zero.
# MODEL_NAME=AE_style_combined_v2_plan python train_style_chords.py
MODELS_PARAMETERS['AE_style_combined_v2_plan'] = {
    **MODELS_PARAMETERS['AE_style_combined_v2_chords'],
    'model_type': 'AE_style_combined_plan',
    'description': 'AE_style_combined_v2_chords (frozen) with a key-plan adapter: current key, next key and notes until it',
    'init_from_ckpt': MODELS_PARAMETERS['AE_style_combined_v2_chords']['ckpt_file_name'],
    'ckpt_file_name': './save_models/AE_style_combined_v2_plan_best_558_eps_333723_steps_0.6239_val_loss.pth',  # Best: ..._plan_best_<epoch>_eps_....pth
    'dataset_train_path': './Training-Data/giantmidi_full_w_chords_unseen_no_curated_train.pickle',
    'dataset_val_path': './Training-Data/giantmidi_full_w_chords_unseen_no_curated_test.pickle',
    'chord_clear_min_rate': 0.0,  # windows around any labelled note
    'chord_onset_prob': 0.0,  # no onset windows or weights: every note counts the same
    'chord_onset_weight': 0.0,
    'plan_timing_noise': 1.5,
    'plan_future_dropout': 0.25,
    'plan_chord_window_prob': 0.5,  # windows where the frozen chord adapter gets the real chords
    'plan_replan_prob': 0.25,  # training windows that announce a wrong next key until a random note
}


def detect_model_type(model):

    seq_len = model.max_seq_len
    pad_idx = model.pad_value

    model_type = 'unknown'
    model_idx = -1

    for i, np in enumerate(MODELS_PARAMETERS.items()):
        if np[1]['seq_len'] == seq_len and np[1]['pad_idx'] == pad_idx:
            model_type = np[0]
            model_idx = i
            break

    return model_type, model_idx

#===================================================================================================

def get_model_hparams(model_name, base_hparams=None):
    """
    Get hyperparameters for a specific model by merging model-specific parameters
    with default hyperparameters.
    
    Parameters:
    -----------
    model_name : str
        The name of the model (must exist in MODELS_PARAMETERS)
    base_hparams : dict, optional
        Base hyperparameters dictionary to merge with. If None, will import from params.py
        
    Returns:
    --------
    dict
        Merged hyperparameters dictionary with model-specific values overriding defaults
    """
    if base_hparams is None:
        from params import DEFAULT_HPARAMS
        base_hparams = DEFAULT_HPARAMS
    
    # Start with a copy of base hyperparameters
    hparams = base_hparams.copy()
    
    # Check if model exists
    if model_name not in MODELS_PARAMETERS:
        print(f"Warning: Model '{model_name}' not found in MODELS_PARAMETERS")
        print("Available models:", list(MODELS_PARAMETERS.keys()))
        return hparams
    
    # Merge model-specific parameters
    model_params = MODELS_PARAMETERS[model_name]
    hparams.update(model_params)
    hparams['model_name'] = model_name

    return hparams

#===================================================================================================
# This is the end of models Python module
#===================================================================================================
