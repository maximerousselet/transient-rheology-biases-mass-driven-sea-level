import logging
import os
import socket
import subprocess
import time
import urllib
from ftplib import FTP
import urllib.error

def download_data(solution_config:dict[str,str], out_dir:str, strict_check:bool=False, verbose:bool=False):
    if solution_config['protocol'] == "podaac-data-suscriber":
        _download_data_podaac_data_suscriber(solution_config, out_dir, verbose)
    elif solution_config['protocol'] == "ftp":
        _download_data_ftp(solution_config, out_dir, strict_check, verbose)
    elif solution_config['protocol'] == "https":
        _download_data_https(solution_config, out_dir, verbose)
    else:
        print("Protocol currently not supported... ")
        
def _download_data_podaac_data_suscriber(solution_config:dict[str,str], out_dir:str, verbose:bool):
    
    start_date = "2000-01-01T00:00:01Z"
    end_date = time.localtime(time.time())
    end_date = f"{end_date.tm_year:04d}-{end_date.tm_mon:02d}-{end_date.tm_mday:02d}T{end_date.tm_hour:02d}:{end_date.tm_min:02d}:{end_date.tm_sec:02d}Z"
    
    extension = ""
    if 'extension' in solution_config.keys():
        extension = solution_config['extension']
        
    downloader_args = [
        'podaac-data-downloader',
        '-c',
        solution_config['collection'],
        '-d',
        out_dir,
        '-sd',
        start_date,
        '-ed',
        end_date,
        '-e',
        extension
    ]
    
    try:
        _ = subprocess.run(downloader_args, capture_output=(not verbose), text=True, check=True)
    except subprocess.CalledProcessError as e:
        logging.error(f"Error while calling podaac-data-downloader: {e}.")
        logging.error(f"\tCould not download {solution_config['collection']}.")
        logging.error("\tError could be caused by no internet connection, credentials of podaac service (.netrc file) are not accessible or wrong/inacessible collection given.")
        
        
def _download_data_ftp(solution_config:dict[str,str], out_dir:str, strict_check:bool, verbose:bool):
    
    downloaded_files = os.listdir(out_dir)
    
    try:
        with FTP(solution_config['url']) as ftp:
            ftp.login()
            ftp.cwd(solution_config['directory'])
            files = ftp.nlst()
            
            for file in files:
                to_download = False
                if file not in downloaded_files:
                    to_download = True
                elif strict_check:
                    downloaded_files.index(file)
                    local_size = os.path.getsize(os.path.join(out_dir, file))
                    ftp.sendcmd("TYPE i")
                    remote_size = ftp.size(file)
                    
                    if local_size != remote_size:
                        to_download = True
                        if verbose:
                            logging.warning(f"File {file} is not the same size as the remote file. Will be downloaded again...")
                    
                if to_download:
                    if verbose:
                        print(file)
                    with open(os.path.join(out_dir, file), "wb") as f:
                        ftp.retrbinary(f"RETR {file}", f.write)
                        
    except socket.gaierror as e:
        logging.error(f"Adress error: {e}.")
        logging.error(f"\tCould not connect to {solution_config['url']}.")
    except TimeoutError as e:
        logging.error(f"Timeout error: {e}.")
        logging.error(f"\tIssue when connecting to {solution_config['url']}.")
        

def _download_data_https(solution_config:dict[str,str], out_dir:str, verbose:bool):
    
    try:
        temp_file = os.path.join(out_dir, os.path.basename(solution_config['url']+".tmp"))          # Avoid to remove file before downloading new one
        urllib.request.urlretrieve(solution_config['url'], temp_file)
        
        if os.path.basename(solution_config['url']) in os.listdir(out_dir):
            os.remove(os.path.join(out_dir, os.path.basename(solution_config['url'])))
            
        os.rename(temp_file, temp_file.replace('.tmp', ''))
    except urllib.error.URLError as e:
        logging.error(f"Name resolution error: {e}.")
        logging.error(f"\tCould not download {solution_config['url']}.")
        
        