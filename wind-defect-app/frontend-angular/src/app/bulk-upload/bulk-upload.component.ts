import { Component, OnDestroy } from '@angular/core';
import { CommonModule } from '@angular/common';
import { HttpClient, HttpClientModule } from '@angular/common/http';
import { interval, Subscription } from 'rxjs';

@Component({
  selector: 'app-bulk-upload',
  standalone: true,
  imports: [CommonModule, HttpClientModule],
  templateUrl: './bulk-upload.component.html',
  styleUrls: ['./bulk-upload.component.scss']
})
export class BulkUploadComponent implements OnDestroy {
  selectedFiles: File[] = [];
  uploading = false;
  progress = { processed: 0, total: 0, percentage: 0 };
  displayProgress = 0; // for smooth animation
  private apiUrl = 'http://localhost:5000';
  private progressSub?: Subscription;
  circumference = 2 * Math.PI * 60; // radius = 60 for circular progress

  constructor(private http: HttpClient) {}

  // ---------------- File Selection ----------------
  onFilesSelected(event: any) {
    this.selectedFiles = Array.from(event.target.files);
  }

  // ---------------- Bulk Upload ----------------
  startBulkUpload() {
    if (this.selectedFiles.length === 0) {
      alert('Please select at least one image.');
      return;
    }

    const formData = new FormData();
    this.selectedFiles.forEach(file => formData.append('files', file));
    this.uploading = true;
    this.progress = { processed: 0, total: this.selectedFiles.length, percentage: 0 };

    // Start polling before upload completes
    this.progressSub = interval(1000).subscribe(() => {
      this.http.get(`${this.apiUrl}/progress`).subscribe({
        next: (data: any) => {
          this.animateProgressTo(data.percentage);
          this.progress = data;
        },
        error: (err) => console.error('Progress polling error:', err)
      });
    });

    this.http.post(`${this.apiUrl}/bulk_predict`, formData).subscribe({
      next: () => {
        this.uploading = false;
        this.animateProgressTo(100);
        setTimeout(() => {
          alert('✅ Bulk processing completed!');
        }, 500);
        if (this.progressSub) this.progressSub.unsubscribe();
      },
      error: (err) => {
        console.error(err);
        this.uploading = false;
        if (this.progressSub) this.progressSub.unsubscribe();
      }
    });
  }

  // ---------------- Animate Progress ----------------
  animateProgressTo(target: number) {
    const step = () => {
      const diff = target - this.displayProgress;
      if (Math.abs(diff) > 0.5) {
        this.displayProgress += diff * 0.1; // easing animation
        requestAnimationFrame(step);
      } else {
        this.displayProgress = target;
      }
    };
    step();
  }

  ngOnDestroy() {
    if (this.progressSub) this.progressSub.unsubscribe();
  }
}
