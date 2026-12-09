import { Routes } from '@angular/router';
import { LoginComponent } from './login/login.component';
import { DashboardComponent } from './dashboard/dashboard.component';
import { ResultsComponent } from './results/results.component';
import { AboutComponent } from './about/about.component';
import { SidenavComponent } from './sidenav/sidenav.component';
import { CommonModule } from '@angular/common';
import { ReportedIssuesComponent } from './reported-issues/reported-issues.component';
import { BulkUploadComponent } from './bulk-upload/bulk-upload.component';
import { FmeaComponent } from './fmea/fmea.component';


export const routes: Routes = [
  { path: '', redirectTo: 'login', pathMatch: 'full' },
  { path: 'login', component: LoginComponent },
  {
    path: '',
    component: SidenavComponent,
    children: [
      { path: 'dashboard', component: DashboardComponent },
      { path: 'results', component: ResultsComponent },
      { path: 'about', component: AboutComponent },
      { path: 'reports', component: ReportedIssuesComponent },
      { path: 'fmea', component: FmeaComponent },
      { path: 'bulk-upload', component: BulkUploadComponent }
    ],
  },
  { path: '**', redirectTo: 'login' }
];
