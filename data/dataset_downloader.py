import os
import requests
import zipfile
import tarfile
from pathlib import Path
from typing import Optional, Dict, Any
import logging
from tqdm import tqdm
import kaggle

class DatasetDownloader:
    """
    Handles downloading datasets from Kaggle and research sources.
    """

    def __init__(self, kaggle_username: Optional[str] = None, kaggle_key: Optional[str] = None):
        """
        Initialize the downloader.

        Args:
            kaggle_username: Kaggle username for API access
            kaggle_key: Kaggle API key
        """
        self.logger = logging.getLogger(__name__)

        # Set up Kaggle API credentials if provided
        if kaggle_username and kaggle_key:
            os.environ['KAGGLE_USERNAME'] = kaggle_username
            os.environ['KAGGLE_KEY'] = kaggle_key
            kaggle.api.authenticate()
            self.logger.info("Kaggle API authenticated")
        else:
            self.logger.warning("Kaggle credentials not provided - Kaggle downloads will fail")

    def download_kaggle_dataset(self, dataset_slug: str, output_dir: str = "./data/external") -> str:
        """
        Download a dataset from Kaggle.

        Args:
            dataset_slug: Kaggle dataset slug (owner/dataset-name)
            output_dir: Directory to save the dataset

        Returns:
            Path to the downloaded dataset directory
        """
        try:
            # Create output directory
            Path(output_dir).mkdir(parents=True, exist_ok=True)

            # Download dataset
            self.logger.info(f"Downloading Kaggle dataset: {dataset_slug}")
            kaggle.api.dataset_download_files(dataset_slug, path=output_dir, unzip=True)

            # Find the dataset directory
            dataset_name = dataset_slug.split('/')[-1]
            dataset_path = os.path.join(output_dir, dataset_name)

            self.logger.info(f"Dataset downloaded to: {dataset_path}")
            return dataset_path

        except Exception as e:
            self.logger.error(f"Failed to download Kaggle dataset {dataset_slug}: {str(e)}")
            raise

    def download_research_dataset(self, url: str, output_dir: str = "./data/external",
                                filename: Optional[str] = None) -> str:
        """
        Download a dataset from a research source URL.

        Args:
            url: URL to download from
            output_dir: Directory to save the dataset
            filename: Optional filename for the download

        Returns:
            Path to the downloaded file
        """
        try:
            # Create output directory
            Path(output_dir).mkdir(parents=True, exist_ok=True)

            # Determine filename
            if not filename:
                filename = url.split('/')[-1]
                if not filename:
                    filename = "downloaded_dataset.txt"

            output_path = os.path.join(output_dir, filename)

            # Download with progress bar
            self.logger.info(f"Downloading from: {url}")
            response = requests.get(url, stream=True)
            response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))

            with open(output_path, 'wb') as f, tqdm(
                desc=filename,
                total=total_size,
                unit='iB',
                unit_scale=True,
                unit_divisor=1024,
            ) as pbar:
                for data in response.iter_content(chunk_size=1024):
                    size = f.write(data)
                    pbar.update(size)

            # Extract if it's an archive
            if output_path.endswith(('.zip', '.tar.gz', '.tgz')):
                extracted_path = self._extract_archive(output_path, output_dir)
                self.logger.info(f"Dataset extracted to: {extracted_path}")
                return extracted_path
            else:
                self.logger.info(f"Dataset downloaded to: {output_path}")
                return output_path

        except Exception as e:
            self.logger.error(f"Failed to download from {url}: {str(e)}")
            raise

    def _extract_archive(self, archive_path: str, extract_to: str) -> str:
        """
        Extract archive files.

        Args:
            archive_path: Path to the archive
            extract_to: Directory to extract to

        Returns:
            Path to extracted contents
        """
        extract_path = os.path.splitext(archive_path)[0]  # Remove extension

        if archive_path.endswith('.zip'):
            with zipfile.ZipFile(archive_path, 'r') as zip_ref:
                zip_ref.extractall(extract_path)
        elif archive_path.endswith(('.tar.gz', '.tgz')):
            with tarfile.open(archive_path, 'r:gz') as tar_ref:
                tar_ref.extractall(extract_path)

        # Clean up archive file
        os.remove(archive_path)

        return extract_path

    def list_kaggle_datasets(self, search_term: str, max_results: int = 10) -> list:
        """
        Search for datasets on Kaggle.

        Args:
            search_term: Term to search for
            max_results: Maximum number of results to return

        Returns:
            List of dataset information
        """
        try:
            datasets = kaggle.api.datasets_list(search=search_term, sort_by='hottest')
            return [{
                'title': d.title,
                'slug': f"{d.ownerName}/{d.slug}",
                'url': d.url,
                'size': d.size,
                'lastUpdated': d.lastUpdated
            } for d in datasets[:max_results]]

        except Exception as e:
            self.logger.error(f"Failed to search Kaggle datasets: {str(e)}")
            return []
