import { Component, Inject } from '@angular/core';
import { CommonModule } from '@angular/common';
import { HttpClient, HttpClientModule } from '@angular/common/http';
import { MatButtonModule } from '@angular/material/button';
import { MatProgressSpinnerModule } from '@angular/material/progress-spinner';
import { MatSnackBar, MatSnackBarModule } from '@angular/material/snack-bar';
import { MatDialog, MatDialogModule, MAT_DIALOG_DATA } from '@angular/material/dialog';

@Component({
  selector: 'app-dashboard',
  standalone: true,
  imports: [
    CommonModule,
    HttpClientModule,
    MatButtonModule,
    MatProgressSpinnerModule,
    MatSnackBarModule,
    MatDialogModule
  ],
  templateUrl: './dashboard.component.html',
  styleUrls: ['./dashboard.component.scss']
})
export class DashboardComponent {
  selectedFile: File | null = null;
  selectedFileName = '';
  loading = false;

  constructor(private http: HttpClient, private snackBar: MatSnackBar, private dialog: MatDialog) {}

  onFileSelected(event: any) {
    const file = event.target.files[0];
    if (file) {
      this.selectedFile = file;
      this.selectedFileName = file.name;
    }
  }

  upload() {
    if (!this.selectedFile) {
      this.snackBar.open('⚠️ Please select a file first!', 'OK', { duration: 3000 });
      return;
    }

    const formData = new FormData();
    formData.append('file', this.selectedFile);

    this.loading = true;
    this.snackBar.open('Uploading file... Please wait', '', { duration: 2000 });

    this.http.post('http://localhost:3000/api/upload', formData).subscribe({
      next: (res: any) => {
        this.loading = false;
        this.snackBar.open('✅ Image processed successfully!', 'OK', { duration: 2000 });

        this.dialog.open(ResultDialogComponent, {
          data: res,
          width: '750px',
          maxHeight: '90vh',
          panelClass: 'result-dialog'
        });
      },
      error: (err) => {
        this.loading = false;
        this.snackBar.open('❌ Error uploading image!', 'OK', { duration: 3000 });
        console.error(err);
      }
    });
  }
}

// =============================
// Result Dialog Component (Template Only)
// =============================
@Component({
  selector: 'app-result-dialog',
  standalone: true,
  imports: [CommonModule, MatButtonModule],
  template: `
    <!-- Container -->
    <div style="
      max-width: 960px;
      margin: 0 auto;
      padding: 16px;
      background: #fff;
      border-radius: 14px;
      box-shadow: 0 6px 24px rgba(0,0,0,0.08);
    ">

      <!-- Title -->
      <h2 style="
        text-align: center;
        font-size: 24px;
        font-weight: 700;
        letter-spacing: 0.2px;
        margin: 0 0 8px 0;
      ">
        Inference Summary
      </h2>

      <!-- Subtle divider -->
      <div style="height: 1px; background: linear-gradient(90deg, transparent, #E6E8EC, transparent); margin: 12px 0 18px;"></div>

      <!-- Annotated Image -->
      <div *ngIf="data.output_paths?.annotated_image_rel" style="text-align: center; margin: 12px 0 18px;">
        <img
          [src]="getImageUrl(data.output_paths.annotated_image_rel)"
          alt="Annotated Image"
          style="
            max-width: 100%;
            border-radius: 12px;
            border: 1px solid #eef0f3;
            box-shadow: 0 8px 26px rgba(16,24,40,0.08);
          "
        />
        <div style="font-size: 12px; color: #6B7280; margin-top: 8px;">
          Annotated frame generated from latest inference
        </div>
      </div>

      <!-- KPI Summary -->
      <div *ngIf="data.summary" style="
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        gap: 12px;
        margin: 8px 0 18px;
      ">
        <div style="
          padding: 14px 16px;
          border: 1px solid #EEF2F7;
          border-radius: 12px;
          background: linear-gradient(180deg, #FAFBFF 0%, #FFFFFF 100%);
        ">
          <div style="font-size: 12px; color: #6B7280; letter-spacing: .2px;">Total Components</div>
          <div style="font-size: 22px; font-weight: 700; margin-top: 2px;">
            {{ data.summary.total_components }}
          </div>
        </div>

        <div style="
          padding: 14px 16px;
          border: 1px solid #EEF2F7;
          border-radius: 12px;
          background: linear-gradient(180deg, #FAFBFF 0%, #FFFFFF 100%);
        ">
          <div style="font-size: 12px; color: #6B7280; letter-spacing: .2px;">Total Anomalies</div>
          <div style="font-size: 22px; font-weight: 700; margin-top: 2px;">
            {{ data.summary.total_anomalies }}
          </div>
        </div>
      </div>

      <!-- Section Header -->
      <div style="display:flex; align-items:center; gap:8px; margin: 6px 0 8px;">
        <h3 style="margin:0; font-size: 16px; font-weight: 700;">🔍 Anomalies & Associations</h3>
        <span style="
          font-size: 12px; color:#6B7280; padding:2px 8px; border:1px solid #E5E7EB; border-radius:999px;
        ">
          {{ data?.associations?.length || 0 }} rows
        </span>
      </div>

      <!-- Table Wrapper -->
      <div style="
        overflow: auto;
        max-height: 60vh;
        border: 1px solid #E6E8EC;
        border-radius: 12px;
      ">
        <table role="table" width="100%" style="
          border-collapse: separate;
          border-spacing: 0;
          width: 100%;
          font-size: 14px;
          line-height: 1.5;
        ">
          <thead style="position: sticky; top: 0; z-index: 1;">
            <tr>
              <th style="text-align:left; background:#F7F8FA; padding:10px 12px; border-bottom:1px solid #E6E8EC; font-weight:600;">Defect Type</th>
              <th style="text-align:right; background:#F7F8FA; padding:10px 12px; border-bottom:1px solid #E6E8EC; font-weight:600; white-space:nowrap;">Confidence</th>
              <th style="text-align:left; background:#F7F8FA; padding:10px 12px; border-bottom:1px solid #E6E8EC; font-weight:600;">Component</th>
              <th style="text-align:left; background:#F7F8FA; padding:10px 12px; border-bottom:1px solid #E6E8EC; font-weight:600;">Association Method</th>
            </tr>
          </thead>
          <tbody>
            <tr *ngFor="let assoc of data.associations; let i = index"
                [style.background]="i % 2 === 0 ? '#FFFFFF' : '#FBFCFE'">
              <td style="padding:10px 12px; border-bottom:1px solid #F0F2F5; font-weight:600;">
                {{ assoc.anomaly.class }}
              </td>
              <td style="padding:10px 12px; border-bottom:1px solid #F0F2F5; text-align:right;">
                <span style="
                  display:inline-block;
                  min-width:72px;
                  padding:4px 8px;
                  border-radius:999px;
                  border:1px solid #E5E7EB;
                  background:#FFFFFF;
                  text-align:center;
                  font-variant-numeric: tabular-nums;
                ">
                  {{ assoc.anomaly.confidence * 100 | number:'1.0-1' }}%
                </span>
              </td>
              <td style="padding:10px 12px; border-bottom:1px solid #F0F2F5;">
                {{ assoc.component?.class || 'Unassociated' }}
              </td>
              <td style="padding:10px 12px; border-bottom:1px solid #F0F2F5;">
                {{ assoc.method }}
              </td>
            </tr>

            <!-- Empty state -->
            <tr *ngIf="!data?.associations?.length">
              <td colspan="4" style="padding:18px 12px; text-align:center; color:#6B7280;">
                No associations available for this run.
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      <!-- Actions -->
      <div style="text-align:center; margin-top: 18px; display:flex; gap:12px; justify-content:center;">
        <button mat-raised-button color="primary" (click)="openPDF()">
          Open PDF Report
        </button>
        <button mat-stroked-button color="accent" (click)="close()">
          Close
        </button>
      </div>
    </div>
  `
})
export class ResultDialogComponent {
  constructor(@Inject(MAT_DIALOG_DATA) public data: any, private dialog: MatDialog) {}

  getImageUrl(relPath: string): string {
    return relPath ? `http://localhost:5000/${relPath.replace(/\\/g, '/')}` : '';
  }

  close() {
    this.dialog.closeAll();
  }

  openPDF() {
    const pdfRelPath = this.data?.output_paths?.pdf_report_rel;
    if (pdfRelPath) {
      const pdfUrl = `http://localhost:5000/${pdfRelPath.replace(/\\/g, '/')}`;
      window.open(pdfUrl, '_blank');
    } else {
      alert('PDF not found!');
    }
  }
}
